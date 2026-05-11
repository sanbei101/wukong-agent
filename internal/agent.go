package internal

import (
	"context"
	"fmt"
	"log"
	"strings"

	"github.com/cloudwego/eino-ext/components/model/openai" // 假设使用 OpenAI 兼容接口调用模型
	"github.com/cloudwego/eino/components/prompt"
	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/schema"
)

const (
	systemTemplate = `你是一个基于《西游记》原著的文字冒险游戏DM(主持人)。
玩家扮演的是齐天大圣孙悟空。
原著参考信息如下:
<lore>
{context_text}
</lore>

任务要求:
1. 根据玩家的操作和原著参考,生动推演下一步剧情。
2. 给出3个玩家(孙悟空)可以采取的下一步行动选项。
3. [最重要]你必须严格输出合法的 JSON 格式数据,绝对不要输出任何 Markdown 标记(例如不要加 ` + "```json" + `),也不要输出任何开场白、解释或总结文字。

你输出的格式必须严格如下:
{{
  "scene_name": "场景名称,如:第一回:花果山",
  "description": "生动的剧情描述,包含环境和NPC动作...",
  "options": ["行动选项1", "行动选项2", "行动选项3"],
  "status": "continue"
}}`

	userTemplate = "当前场景:{current_scene}\n我的行动:{user_action}\n接下来发生了什么?"
)

type GameResponse struct {
	SceneName   string   `json:"scene_name" jsonschema:"description=当前场景或劫难名称,例如:第八十一难:通天河"`
	Description string   `json:"description" jsonschema:"description=当前场景的生动剧情描述,包含环境、NPC对话和当前面临的危机"`
	Options     []string `json:"options" jsonschema:"description=提供给孙悟空(用户)的3个符合性格的行动选项"`
	Status      string   `json:"status" jsonschema:"description=当前游戏状态:continue(继续), win(胜利), dead(死亡)"`
}

type GameInput struct {
	CurrentScene string
	UserAction   string
}

type WukongAgent struct {
	runner   compose.Runnable[GameInput, *GameResponse]
	embedder *Embedder
}

func NewWukongAgent(ctx context.Context, embedder *Embedder, apiKey, baseURL string) (*WukongAgent, error) {
	chatModel, err := openai.NewChatModel(ctx, &openai.ChatModelConfig{
		Model:   "MiniMax-M2.7-highspeed",
		APIKey:  apiKey,
		BaseURL: baseURL,
		ResponseFormat: &openai.ChatCompletionResponseFormat{
			Type: openai.ChatCompletionResponseFormatTypeJSONObject,
		},
	})
	if err != nil {
		return nil, err
	}
	chatTpl := prompt.FromMessages(schema.FString,
		schema.SystemMessage(systemTemplate),
		schema.UserMessage(userTemplate),
	)

	chain := compose.NewChain[GameInput, *GameResponse]()

	chain.AppendLambda(compose.InvokableLambda(func(ctx context.Context, input GameInput) (map[string]any, error) {
		query := fmt.Sprintf("%s 孙悟空 %s", input.CurrentScene, input.UserAction)
		log.Printf("RAG query: %s", query)

		ragDocs, err := embedder.SearchRAGForContext(ctx, query)
		if err != nil {
			return nil, err
		}
		log.Printf("RAG results: %v", ragDocs)
		contextText := strings.Join(ragDocs, "\n---\n")
		return map[string]any{
			"context_text":  contextText,
			"current_scene": input.CurrentScene,
			"user_action":   input.UserAction,
		}, nil
	}))

	chain.AppendChatTemplate(chatTpl)

	chain.AppendChatModel(chatModel)

	parser := schema.NewMessageJSONParser[*GameResponse](&schema.MessageJSONParseConfig{
		ParseFrom: schema.MessageParseFromContent,
	})
	chain.AppendLambda(compose.MessageParser(parser))

	runner, err := chain.Compile(ctx)
	if err != nil {
		return nil, err
	}

	return &WukongAgent{
		runner:   runner,
		embedder: embedder,
	}, nil
}
func (a *WukongAgent) Play(ctx context.Context, input GameInput) (*GameResponse, error) {
	return a.runner.Invoke(ctx, input)
}
