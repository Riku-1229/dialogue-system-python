import os
import sys
import re

# --- CUDAパスの強制追加 ---
cuda_bin_x64 = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64"
if os.path.exists(cuda_bin_x64):
    os.add_dll_directory(cuda_bin_x64)

# --- ライブラリのインポート ---
try:
    from llama_cpp import Llama
    import speech_recognition as sr
except ImportError as e:
    sys.stderr.write(f"必要なライブラリが足りません: {e}\n")
    sys.exit(1)

# 出力設定
sys.stdout.reconfigure(encoding="utf-8")

# 1. LLMのロード
sys.stderr.write("DEBUG: モデルをロード中...\n")
llm = Llama(
    model_path="./models/gemma-2-2b-it-Q4_K_M.gguf",
    n_gpu_layers=-1, # GPUをフル活用
    n_ctx=1024, # コンテキストサイズを拡大
    n_threads=8, # スレッド数を増やす
)

def main():
    recognizer = sr.Recognizer()
    mic = sr.Microphone()
    
    sys.stderr.write("SYSTEM: 準備完了。話しかけてください。\n")

    while True:
        with mic as source:
            recognizer.adjust_for_ambient_noise(source)
            try:
                sys.stderr.write("LISTENING...\n")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
                user_text = recognizer.recognize_google(audio, language='ja-JP')
                
                sys.stderr.write(f"USER: {user_text}\n")

                # LLMで思考
                prompt = f"<start_of_turn>user\n{user_text}\n短く答えて。<end_of_turn>\n<start_of_turn>model\n"
                output = llm(prompt, max_tokens=64, stop=["<end_of_turn>"])
                answer = output["choices"][0]["text"].strip()

                # MMDAgent-EXへ送信
                print(f"SYNTH_START|0|mei_voice_normal|{answer}")
                sys.stdout.flush()

            except sr.UnknownValueError:
                continue # 聞き取れなかった場合はスルー
            except Exception as e:
                sys.stderr.write(f"ERROR: {e}\n")

if __name__ == "__main__":
    main()