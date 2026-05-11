package internal

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/pgvector/pgvector-go"
	"github.com/sanbei101/wukong-agent/internal/db"
)

const (
	EmbedModel    = "Qwen/Qwen3-Embedding-4B"
	MaxChunkRunes = 500
	OverlapRunes  = 100
	BatchSize     = 100
	Dimension     = 1536
)

type Embedder struct {
	AiClient *Client
	DB       *db.Queries
}

type Chunk struct {
	Content  string
	Metadata map[string]any
}

var chapterRe = regexp.MustCompile(`^第[一二三四五六七八九十百千万0-9]+[回章]`)

func (e *Embedder) ChunkFile(filePath string) ([]Chunk, error) {
	file, err := os.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("打开文件失败: %w", err)
	}
	defer file.Close()

	var chunks []Chunk
	var chapterContent strings.Builder
	currentChapter := "前言/引言"

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			if chapterContent.Len() > 0 {
				chapterContent.WriteString("\n")
			}
			continue
		}

		// 检测是否是章节标题
		if chapterRe.MatchString(line) {
			if chapterContent.Len() > 0 {
				chapterChunks := e.chunkText(chapterContent.String(), currentChapter, MaxChunkRunes, OverlapRunes)
				chunks = append(chunks, chapterChunks...)
				chapterContent.Reset()
			}
			currentChapter = e.extractChapterName(line)
			chapterContent.WriteString(line + "\n")
			continue
		}

		chapterContent.WriteString(line + "\n")
	}

	if chapterContent.Len() > 0 {
		chapterChunks := e.chunkText(chapterContent.String(), currentChapter, MaxChunkRunes, OverlapRunes)
		chunks = append(chunks, chapterChunks...)
	}

	return chunks, scanner.Err()
}

// chunkText 使用滑动窗口按句子将长文本切分
func (e *Embedder) chunkText(text string, chapter string, maxLen, overlap int) []Chunk {
	var result []Chunk

	// 先将整章文本细粒度切分为"句子"集合
	sentences := e.splitIntoSentences(text)

	var currentChunk []string
	currentLen := 0

	for i := 0; i < len(sentences); {
		sentence := sentences[i]
		sLen := utf8.RuneCountInString(sentence)

		if sLen > maxLen {
			if currentLen > 0 {
				result = append(result, e.createChunk(currentChunk, chapter))
				currentChunk = nil
				currentLen = 0
			}
			subChunks := e.splitLongSentence(sentence, maxLen)
			for _, sc := range subChunks {
				result = append(result, e.createChunk([]string{sc}, chapter))
			}
			i++
			continue
		}

		if currentLen+sLen > maxLen && currentLen > 0 {
			result = append(result, e.createChunk(currentChunk, chapter))

			keepIdx := len(currentChunk)
			overlapLen := 0
			for j := len(currentChunk) - 1; j >= 0; j-- {
				jLen := utf8.RuneCountInString(currentChunk[j])
				if overlapLen+jLen > overlap {
					break
				}
				overlapLen += jLen
				keepIdx = j
			}

			overlapSlice := make([]string, len(currentChunk)-keepIdx)
			copy(overlapSlice, currentChunk[keepIdx:])

			currentChunk = overlapSlice
			currentLen = overlapLen
		} else {
			currentChunk = append(currentChunk, sentence)
			currentLen += sLen
			i++
		}
	}

	if len(currentChunk) > 0 {
		result = append(result, e.createChunk(currentChunk, chapter))
	}

	return result
}

func (e *Embedder) splitIntoSentences(text string) []string {
	var sentences []string
	var current []rune
	runes := []rune(text)

	for i := 0; i < len(runes); i++ {
		r := runes[i]
		current = append(current, r)

		// 触发条件：中文句号、半角标点、换行
		if r == '。' || r == '!' || r == '?' || r == ';' || r == '\n' {

			// 探测下一位：如果紧跟的是半角引号，将其合并到当前句子中
			if i+1 < len(runes) && (runes[i+1] == '"' || runes[i+1] == '\'') {
				current = append(current, runes[i+1])
				i++ // 游标前移，跳过这个引号
			}

			// 清理空白，避免纯换行符变成空块
			sentence := strings.TrimSpace(string(current))
			if sentence != "" {
				sentences = append(sentences, sentence)
			}
			current = nil
		}
	}

	// 处理末尾剩余文本
	if len(current) > 0 {
		sentence := strings.TrimSpace(string(current))
		if sentence != "" {
			sentences = append(sentences, sentence)
		}
	}
	return sentences
}

func (e *Embedder) splitLongSentence(text string, maxLen int) []string {
	var result []string
	runes := []rune(text)
	for len(runes) > maxLen {
		result = append(result, string(runes[:maxLen]))
		runes = runes[maxLen:]
	}
	if len(runes) > 0 {
		result = append(result, string(runes))
	}
	return result
}

func (e *Embedder) createChunk(sentences []string, chapter string) Chunk {
	content := strings.TrimSpace(strings.Join(sentences, ""))
	return Chunk{
		Content: content,
		Metadata: map[string]any{
			"chapter": chapter,
			"type":    "prose",
		},
	}
}

func (e *Embedder) extractChapterName(line string) string {
	return strings.TrimRight(strings.TrimSpace(line), ",。、::")
}

// EmbedAndSave 将文本嵌入并批量保存到数据库
func (e *Embedder) EmbedAndSave(ctx context.Context, chunks []Chunk) error {
	total := len(chunks)
	log.Printf("开始处理 %d 个文本块...\n", total)

	for i := 0; i < len(chunks); i += BatchSize {
		end := min(i+BatchSize, total)

		batch := chunks[i:end]
		log.Printf("处理 %d-%d / %d\n", i+1, end, total)

		inputs := make([]string, len(batch))
		for j, chunk := range batch {
			inputs[j] = chunk.Content
		}

		resp, err := e.AiClient.CreateEmbeddings(ctx, EmbeddingRequest{
			Model:          EmbedModel,
			Input:          inputs,
			EncodingFormat: "float",
			Dimensions:     Dimension,
		})
		if err != nil {
			return fmt.Errorf("embedding 请求失败 (batch %d): %w", i/BatchSize+1, err)
		}

		insertParams := make([]db.BulkInsertDocumentsParams, 0, len(resp.Data))

		for j, embeddingData := range resp.Data {
			if len(embeddingData.Embedding) != Dimension {
				log.Printf("获取到的向量维度不匹配!期望 %d,实际 %d", Dimension, len(embeddingData.Embedding))
				continue
			}
			metadata, err := json.Marshal(batch[j].Metadata)
			if err != nil || string(metadata) == "null" {
				log.Printf("警告: 序列化 metadata 失败或为空: %v\n", err)
				metadata = []byte("{}")
			}

			embedding := pgvector.NewVector(embeddingData.Embedding)
			insertParams = append(insertParams, db.BulkInsertDocumentsParams{
				Content:   batch[j].Content,
				Embedding: embedding,
				Metadata:  metadata,
			})
		}
		_, err = e.DB.BulkInsertDocuments(ctx, insertParams)
		if err != nil {
			log.Printf("❌ 警告: 批量插入文档失败 (当前批次将被跳过): %v\n", err)
			continue
		}
		if end < total {
			log.Printf("已完成 %.1f%%\n", float64(end)/float64(total)*100)
		}
	}
	log.Printf("完成! 共处理 %d 个文本块\n", total)
	return nil
}

func (e *Embedder) SearchRAG(ctx context.Context, queryText string) error {
	log.Printf("🔍 正在搜索问题: [%s]\n", queryText)

	resp, err := e.AiClient.CreateEmbeddings(ctx, EmbeddingRequest{
		Model:          EmbedModel,
		Input:          []string{queryText},
		EncodingFormat: "float",
		Dimensions:     Dimension,
	})
	if err != nil {
		return fmt.Errorf("查询文本向量化失败: %w", err)
	}

	if len(resp.Data) == 0 || len(resp.Data[0].Embedding) != Dimension {
		return fmt.Errorf("向量化 API 返回数据异常")
	}
	queryEmbedding := pgvector.NewVector(resp.Data[0].Embedding)

	limit := int32(5)

	results, err := e.DB.SearchDocuments(ctx, db.SearchDocumentsParams{
		QueryEmbedding: queryEmbedding,
		LimitCount:     limit,
	})
	if err != nil {
		return fmt.Errorf("数据库向量检索失败: %w", err)
	}
	fmt.Printf("\n🎯 为您找到 %d 个高度相关的段落:\n", len(results))
	fmt.Println(strings.Repeat("=", 60))

	for i, doc := range results {
		var metadata map[string]any
		chapter := "未知章节"
		if len(doc.Metadata) > 0 {
			if err := json.Unmarshal(doc.Metadata, &metadata); err == nil {
				if c, ok := metadata["chapter"].(string); ok {
					chapter = c
				}
			}
		}
		fmt.Printf("[Top %d] 匹配距离: %.4f | 来源: %s\n", i+1, doc.Distance, chapter)

		contentPreview := strings.ReplaceAll(doc.Content, "\n", "")
		if len([]rune(contentPreview)) > 100 {
			contentPreview = string([]rune(contentPreview)[:100]) + "......"
		}
		fmt.Printf("📝 内容: %s\n", contentPreview)
		fmt.Println(strings.Repeat("-", 60))
	}

	return nil
}

func (e *Embedder) SearchRAGForContext(ctx context.Context, queryText string) ([]string, error) {
	resp, err := e.AiClient.CreateEmbeddings(ctx, EmbeddingRequest{
		Model:          EmbedModel,
		Input:          []string{queryText},
		EncodingFormat: "float",
		Dimensions:     Dimension,
	})
	if err != nil {
		return nil, fmt.Errorf("查询文本向量化失败: %w", err)
	}

	if len(resp.Data) == 0 || len(resp.Data[0].Embedding) != Dimension {
		return nil, fmt.Errorf("向量化 API 返回数据异常")
	}
	queryEmbedding := pgvector.NewVector(resp.Data[0].Embedding)

	results, err := e.DB.SearchDocuments(ctx, db.SearchDocumentsParams{
		QueryEmbedding: queryEmbedding,
		LimitCount:     int32(5),
	})
	if err != nil {
		return nil, err
	}
	var docs []string
	for _, doc := range results {
		docs = append(docs, doc.Content)
	}
	return docs, nil
}
