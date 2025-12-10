from datasets import load_dataset
from dotenv import load_dotenv
import os
from pathlib import Path
from huggingface_hub import login 

load_dotenv()
TOKEN = os.environ.get('TOKEN')
DATA_PATH = os.environ.get('DATA_PATH')

# login 함수를 사용하여 토큰을 저장하고 인증
login(token=TOKEN)
dataset = load_dataset("imagenet-1k")

for split in ["train", "validation", "test"]:
    # ImageNet-1k 데이터셋 로드 (이미 캐시되어 있을 것)
    hf_dataset = load_dataset("imagenet-1k", split=split)

    # ImageFolder의 루트 경로 설정
    OUTPUT_ROOT = Path(DATA_PATH) 
    TRAIN_DIR = OUTPUT_ROOT / split

    CLASS_NAMES = [f"{i:03d}" for i in range(1000)]

    # 학습 데이터셋의 루트 폴더와 클래스 폴더 생성
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    for class_name in CLASS_NAMES:
        (TRAIN_DIR / class_name).mkdir(exist_ok=True)
        
    print("ImageNet-1k 데이터셋을 ImageFolder 형식으로 변환 중...")

    # Hugging Face 데이터셋을 PyTorch Dataset처럼 반복
    for i, item in enumerate(hf_dataset):
        image = item['image']      # PIL Image 객체
        label_id = item['label']   # 정수 레이블 (0-999)
        
        # 1. 클래스 이름 결정
        class_name = CLASS_NAMES[label_id]
        
        # 2. 저장할 파일 경로 설정
        file_name = f"{i:08d}.jpg" 
        save_path = TRAIN_DIR / class_name / file_name
        
        # 3. 이미지 저장
        if image.mode == 'RGBA':
            # 이미지를 RGB로 변환 (알파 채널 삭제)
            image = image.convert('RGB')
            
        image.save(save_path)
        
        if (i + 1) % 10000 == 0:
            print(f"  {i + 1}개 이미지 저장 완료.")

    print("변환 완료!")