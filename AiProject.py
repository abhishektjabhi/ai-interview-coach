import cv2
import speech_recognition as sr
from textblob import TextBlob
import sounddevice as sd
import wavio

# 🎤 1️⃣ Record audio
def record_audio(filename="answer.wav", duration=600, fs=44100):
    """
    duration: 300 = 5 min, 600 = 10 min
    """
    print("🎤 Recording started... Speak confidently for your interview!")
    print(f"⏱️ Recording for {duration//60} minutes. Please wait...")

    audio = sd.rec(int(duration * fs), samplerate=fs, channels=2)
    sd.wait()  # Wait until done
    wavio.write(filename, audio, fs, sampwidth=2)
    print(f"✅ Recording finished and saved as {filename}")
# 🗣️ 2️⃣ Convert speech to text
def speech_to_text(filename="answer.wav"):
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio_data = recognizer.record(source)
        try:
            text = recognizer.recognize_google(audio_data)
            print("🗣️ Transcript:", text)
            return text
        except:
            print("❌ Could not recognize speech")
            return ""

# 💬 3️⃣ Analyze answer (sentiment & tone)
def analyze_answer(text):
    if text == "":
        return
    blob = TextBlob(text)
    sentiment = blob.sentiment.polarity
    print("🧠 Sentiment Score:", sentiment)
    if sentiment > 0.2:
        print("🙂 Positive tone — great confidence!")
    elif sentiment < -0.2:
        print("😕 Negative tone — try sounding more confident.")
    else:
        print("😐 Neutral tone — add more energy to your answers.")

# 👀 4️⃣ Analyze facial expressions (basic face detection)
def analyze_face():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)
    print("📸 Camera on! Press 'q' to stop facial analysis.")

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Face Detected", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Interview Facial Analysis", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# 🧩 5️⃣ Main Function
if __name__ == "__main__":
    print("\n🤖 Welcome to AI Interview Coach!")
    record_audio(duration=5)
    text = speech_to_text()
    analyze_answer(text)
    analyze_face()
    print("\n✅ Session complete! Keep practicing to improve your interview skills.")
