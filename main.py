#한개의 mp3 파일을 묵음 기준으로 분할하여, OpenAI Whisper를 사용해 음성 인식을 수행한 뒤 텍스트를 파일명으로 저장하는 Python 코드입니다.

import os
import re
import whisper
from pydub import AudioSegment
from pydub.silence import split_on_silence

def split_mp3_and_transcribe_with_whisper(mp3_file_path, output_folder="split_audio"):
    """
    MP3 파일을 묵음 기준으로 분할하고, OpenAI Whisper를 사용해 
    음성 인식을 수행한 뒤 텍스트를 파일명으로 저장하는 함수입니다.
    """
    # 1. 결과물을 저장할 폴더 생성
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 2. Whisper 모델 로드 (루프 바깥에서 한 번만 로드하여 속도 최적화)
    print("🤖 Whisper AI 모델을 불러오는 중... (최초 실행 시 다운로드로 인해 시간이 걸릴 수 있습니다)")
    # 'base' 모델을 사용합니다. 컴퓨터 사양이 좋다면 'small'이나 'medium'으로 변경하여 정확도를 높일 수 있습니다.
    model = whisper.load_model("small") 

    # 3. 오디오 파일 불러오기
    print(f"\n🎵 '{mp3_file_path}' 파일을 불러오는 중...")
    try:
        audio = AudioSegment.from_mp3(mp3_file_path)
    except FileNotFoundError:
        print(f"❌ 오류: '{mp3_file_path}' 파일을 찾을 수 없습니다.")
        return
    except Exception as e:
        print(f"❌ 오디오를 불러오는 중 오류가 발생했습니다: {e}")
        return

    # 4. 묵음 기준으로 오디오 분할
    print("✂️ 묵음을 기준으로 오디오를 분할하는 중...")
    chunks = split_on_silence(
        audio,
        min_silence_len=500,        # 500ms(0.5초) 이상 묵음일 때 분할
        silence_thresh=audio.dBFS - 14, # 평균보다 14dB 낮은 구간을 묵음으로 간주
        keep_silence=500            # 앞뒤 문맥 유지를 위해 여백을 500ms(0.5초) 남김 (인식률 향상)
    )

    print(f"✅ 총 {len(chunks)}개의 문장(구간)으로 분할되었습니다.\n")

    # 5. 분할된 파일 처리 및 음성 인식
    for i, chunk in enumerate(chunks):
        # 음성 인식을 위한 임시 wav 파일 생성
        temp_wav = os.path.join(output_folder, f"temp_{i}.wav")
        chunk.export(temp_wav, format="wav")

        recognized_text = "음성인식실패"
        
        try:
            # Whisper를 이용한 오프라인 음성 인식 (한국어 강제 설정)
            # result = model.transcribe(temp_wav, language="ko", fp16=False)
            result = model.transcribe(temp_wav, language="en", fp16=False)
            text = result["text"].strip()
            
            if text: # 텍스트가 비어있지 않은 경우
                # 파일명에 사용할 수 없는 특수문자 제거
                safe_text = re.sub(r'[\\/*?:"<>|]', "", text)
                recognized_text = safe_text[:40].strip()  # 최대 40자로 제한
            else:
                recognized_text = "묵음_또는_인식불가"
                
        except Exception as e:
            print(f"[{i+1:03d}] ⚠️ 음성 인식 중 오류 발생: {e}")
            
        finally:
            # 임시 파일 삭제
            if os.path.exists(temp_wav):
                os.remove(temp_wav)

        # 6. 최종 MP3 파일 저장
        file_name = f"{i+1:03d}_{recognized_text}.mp3"
        output_file = os.path.join(output_folder, file_name)
        
        chunk.export(output_file, format="mp3")
        print(f"[{i+1:03d}/{len(chunks)}] 저장 완료: {output_file}")

    print("\n🎉 모든 작업이 완료되었습니다!")

if __name__ == "__main__":
    # 실제 분할할 MP3 파일의 경로 (운영체제 호환성을 위해 os.path.join 사용 권장)
    target_mp3 = os.path.join("mp3", "script.mp3") 
    
    # 만약 절대 경로를 사용한다면 아래처럼 작성하세요:
    # target_mp3 = r"C:\Users\username\Desktop\mp3\script.mp3"
    
    split_mp3_and_transcribe_with_whisper(target_mp3)