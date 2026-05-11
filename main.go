package main

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/joho/godotenv"
	pgxvec "github.com/pgvector/pgvector-go/pgx"
	"github.com/sanbei101/wukong-agent/internal"
	"github.com/sanbei101/wukong-agent/internal/db"
)

func main() {
	ctx := context.Background()
	err := godotenv.Load()
	if err != nil {
		log.Fatal("Error loading .env file")
	}
	dsn := os.Getenv("DATABASE_URL")
	sliconflowKey := os.Getenv("SILICONFLOW_API_KEY")
	config, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		log.Fatal(err)
	}

	config.AfterConnect = func(ctx context.Context, conn *pgx.Conn) error {
		return pgxvec.RegisterTypes(ctx, conn)
	}
	pool, err := pgxpool.NewWithConfig(ctx, config)
	if err != nil {
		log.Fatal("连接数据库失败:", err)
	}
	defer pool.Close()
	query := db.New(pool)
	aiClient := internal.NewClient(sliconflowKey)

	embedder := internal.Embedder{
		AiClient: aiClient,
		DB:       query,
	}

	agentApiKey := os.Getenv("AGENT_API_KEY")
	agentBaseURL := os.Getenv("AGENT_BASE_URL")

	fmt.Println("🚀 正在请大圣归位 (初始化 Agent)...")
	agent, err := internal.NewWukongAgent(ctx, &embedder, agentApiKey, agentBaseURL)
	if err != nil {
		log.Fatalf("初始化 Agent 失败: %v", err)
	}

	fmt.Println("\n" + strings.Repeat("=", 50))
	fmt.Println("🐒 欢迎来到《西游记》文字冒险 - 齐天大圣篇 🐒")
	fmt.Println(strings.Repeat("=", 50))

	currentScene := "第一回:花果山水帘洞"

	fmt.Println("\n[游戏加载中...]")
	initialResp, err := agent.Play(ctx, internal.GameInput{
		CurrentScene: currentScene,
		UserAction:   "我刚刚从石头里蹦出来,四处张望。",
	})
	if err != nil {
		log.Fatalf("开场加载失败: %v", err)
	}

	renderScene(initialResp)
	currentScene = initialResp.SceneName

	scanner := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("\n👉 你的选择是 (输入序号或直接说出你的动作): ")
		if !scanner.Scan() {
			break
		}
		userAction := strings.TrimSpace(scanner.Text())
		if userAction == "quit" || userAction == "exit" {
			fmt.Println("俺老孙去也!游戏结束。")
			break
		}
		if userAction == "" {
			continue
		}

		fmt.Println("\n⏳ 命运的齿轮开始转动 (思考中...)....")

		// 调用 Agent 推演下一步
		resp, err := agent.Play(ctx, internal.GameInput{
			CurrentScene: currentScene,
			UserAction:   userAction,
		})
		if err != nil {
			fmt.Printf("❌ 发生错误: %v\n", err)
			continue
		}

		renderScene(resp)

		if resp.Status == "dead" {
			fmt.Println("\n💀 胜败乃兵家常事,大圣请重新来过!")
			break
		} else if resp.Status == "win" {
			fmt.Println("\n🎉 取得真经,修成正果!恭喜通关!")
			break
		}

		currentScene = resp.SceneName
	}
}

func renderScene(resp *internal.GameResponse) {
	fmt.Println("\n" + strings.Repeat("-", 50))
	fmt.Printf("📍 当前所在: [%s]\n", resp.SceneName)
	fmt.Println(strings.Repeat("-", 50))
	fmt.Printf("📜 剧情发展: \n%s\n\n", resp.Description)

	fmt.Println("💡 你可以考虑以下行动:")
	for i, opt := range resp.Options {
		fmt.Printf("  [%d] %s\n", i+1, opt)
	}
}
