import os
from src.chunking import ChunkingStrategyComparator
from main import load_documents_from_files

def main():
    # 1. Chọn 2-3 file tài liệu bạn muốn test (đảm bảo file có tồn tại trong thư mục data/)
    test_files = [
        "data/01_benh_mach_vanh.txt",
        "data/02_tang_huyet_ap.txt",
        "data/03_suy_tim.txt"
    ]
    
    # 2. Đọc nội dung file bằng hàm đã có
    print("Đang tải tài liệu...")
    docs = load_documents_from_files(test_files)
    
    if not docs:
        print("Không tìm thấy tài liệu nào! Vui lòng kiểm tra lại thư mục data/.")
        return

    # 3. Khởi tạo bộ so sánh
    comparator = ChunkingStrategyComparator()
    chunk_size = 200 # Bạn có thể thay đổi kích thước chunk ở đây

    print(f"\n=== KẾT QUẢ SO SÁNH CHUNKING (Chunk Size: {chunk_size}) ===\n")

    # 4. Chạy vòng lặp qua từng tài liệu và in kết quả
    for doc in docs:
        print(f"📄 Tài liệu: {doc.id} | Nguồn: {doc.metadata.get('source')}")
        print(f"   Độ dài gốc: {len(doc.content)} ký tự")
        print("-" * 60)
        
        # Chạy compare
        results = comparator.compare(doc.content, chunk_size=chunk_size)
        
        # In tiêu đề cột
        print(f"{'Strategy':<20} | {'Chunk Count':<12} | {'Avg Length':<10}")
        print("-" * 60)
        
        # In dữ liệu của từng chiến lược
        for strategy, stats in results.items():
            count = stats["count"]
            avg_length = stats["avg_length"]
            print(f"{strategy:<20} | {count:<12} | {avg_length:<10.1f}")
        
        print("=" * 60 + "\n")

if __name__ == "__main__":
    main()