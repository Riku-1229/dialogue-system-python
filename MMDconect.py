import os
import sys
import re
import time
from llama_cpp import Llama
import speech_recognition as sr

# --- CUDAパスの設定 ---
cuda_bin_x64 = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64"
if os.path.exists(cuda_bin_x64):
    os.add_dll_directory(cuda_bin_x64)

sys.stdout.reconfigure(encoding="utf-8")

# 知識ファイルの読み込み
def load_lab_info():
    file_path = "lab_info.txt"
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    return "堅田研究室の情報は現在準備中です。"

# LLMのロード
sys.stderr.write("DEBUG: 堅田研究室案内モードでロード中...\n")
llm = Llama(
    model_path="./models/gemma-2-2b-it-Q4_K_M.gguf",
    n_gpu_layers=-1, 
    n_ctx=1024,
    n_threads=8,
)

def main():
    lab_data = load_lab_info()
    recognizer = sr.Recognizer()
    
    # 【対策1】音声認識の感度調整
    # 数値を大きくするほど、大きな声を出さないと反応しなくなります（300〜1000の間で調整）
    recognizer.energy_threshold = 600 
    recognizer.dynamic_energy_threshold = False # 自動調整を切って固定する
    
    mic = sr.Microphone()
    sys.stderr.write("SYSTEM: 準備完了。しきい値を固定しました。\n")

    while True:
        with mic as source:
            try:
                sys.stderr.write(f"LISTENING (Threshold: {recognizer.energy_threshold})...\n")
                # phrase_time_limitを短くすることで、話し終わりを早く検知できます
                audio = recognizer.listen(source, timeout=None, phrase_time_limit=5)
                
                user_text = recognizer.recognize_google(audio, language='ja-JP')
                sys.stderr.write(f"USER: {user_text}\n")

                # プロンプト構成
                prompt = f"<start_of_turn>user\n堅田研究室の情報：{lab_data}\n質問：{user_text}\n短く答えて。<end_of_turn>\n<start_of_turn>model\n"
                output = llm(prompt, max_tokens=128, stop=["<end_of_turn>"])
                answer = output["choices"][0]["text"].strip().replace("\n", " ")

                # MMDAgent-EXへ送信
                print(f"SYNTH_START|0|mei_voice_normal|{answer}")
                sys.stdout.flush()
                
                # 【対策2】返答中の耳閉じ（自己認識回避）
                # アバターが喋っている間、少し待機してマイク入力を無視します
                # 文字数に合わせて待機時間を動的に変えるのがコツです
                wait_time = len(answer) * 0.2 + 1.0 # 1文字0.2秒換算 + バッファ1秒
                sys.stderr.write(f"DEBUG: アバター発話中... {wait_time:.1f}秒間待機します。\n")
                time.sleep(wait_time)

            except sr.UnknownValueError:
                continue 
            except Exception as e:
                sys.stderr.write(f"ERROR: {e}\n")
                time.sleep(1)

if __name__ == "__main__":
    main()