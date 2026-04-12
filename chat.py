import sys
from src.agent import KnowledgeBaseAgent
from src.store import EmbeddingStore
from src.embeddings import _mock_embed
# Nếu dùng AI thật, thay _mock_embed bằng LocalEmbedder hoặc OpenAIEmbedder

from main import load_documents_from_files, SAMPLE_FILES, demo_llm
# Nếu dùng AI thật, thay demo_llm bằng hàm gọi API OpenAI/Gemini của bạn


import os
from openai import OpenAI
from dotenv import load_dotenv

# Đọc cấu hình từ file .env vào hệ thống
load_dotenv()

def github_llm(prompt: str) -> str:
    """Hàm gọi LLM thông qua GitHub Models (Sử dụng GitHub Token)"""
    token = os.environ.get("GITHUB_TOKEN")
    
    if not token:
        return "❌ Lỗi: Chưa cấu hình GITHUB_TOKEN trong file .env"
    
    # Khởi tạo client OpenAI nhưng trỏ base_url về server của GitHub (Azure)
    client = OpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=token,
    )
    
    try:
        # Bạn có thể chọn model miễn phí trên GitHub: 
        # "gpt-4o-mini", "gpt-4o", "Meta-Llama-3.1-8B-Instruct", "cohere-command-r"
        response = client.chat.completions.create(
            model="gpt-4o-mini", # Dùng bản mini cho nhanh và đỡ tốn giới hạn (rate limit)
            messages=[
                {
                    "role": "system", 
                    "content": "Bạn là một trợ lý ảo thông minh. Hãy đọc kỹ Context (ngữ cảnh) được cung cấp và trả lời câu hỏi của người dùng. Nếu ngữ cảnh không có thông tin, hãy nói 'Tôi không tìm thấy thông tin trong tài liệu'."
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ],
            temperature=0.2 # Temperature thấp để bot trả lời bám sát tài liệu
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ Lỗi khi gọi GitHub API: {str(e)}"

def start_chat():
    print("⏳ Đang tải dữ liệu và khởi tạo hệ thống. Vui lòng đợi...")
    
    # 1. Đọc tài liệu
    docs = load_documents_from_files(SAMPLE_FILES)
    if not docs:
        print("❌ Không tìm thấy tài liệu nào trong thư mục data/.")
        sys.exit(1)

    # 2. Khởi tạo Database và lưu tài liệu (Chỉ chạy 1 lần)
    store = EmbeddingStore(collection_name="chat_db", embedding_fn=_mock_embed)
    store.add_documents(docs)
    
    # 3. Khởi tạo Agent
    agent = KnowledgeBaseAgent(store=store, llm_fn=github_llm)
    
    print(f"✅ Đã nạp xong {len(docs)} tài liệu!")
    print("="*50)
    print("🤖 CHATBOT RAG ĐÃ SẴN SÀNG! (Gõ 'exit' hoặc 'quit' để thoát)")
    print("="*50)

    # 4. Vòng lặp chat liên tục
    while True:
        try:
            # Nhận câu hỏi từ người dùng
            question = input("\n🧑 Bạn: ").strip()
            
            # Kiểm tra lệnh thoát
            if question.lower() in ['exit', 'quit']:
                print("👋 Tạm biệt!")
                break
            
            # Bỏ qua nếu người dùng ấn Enter mà không nhập gì
            if not question:
                continue
            
            # Agent tìm kiếm và trả lời
            print("🤖 Bot đang suy nghĩ...")
            answer = agent.answer(question, top_k=3)
            
            # In kết quả
            print(f"🤖 Bot: {answer}")

        except KeyboardInterrupt:
            # Xử lý khi người dùng ấn Ctrl+C
            print("\n👋 Tạm biệt!")
            break

if __name__ == "__main__":
    start_chat()