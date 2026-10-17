import os
import sys
import time
import math
import wave
import struct
import shutil
import threading
import subprocess
from pathlib import Path
from typing import Optional

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from config import settings

class EdgeAudioAlarm:
    """
    Module phát cảnh báo âm thanh (buzzer / audio siren) trực tiếp tại thiết bị biên (Edge Device).
    
    Hỗ trợ đa nền tảng:
    1. Linux / Raspberry Pi: aplay (ALSA), paplay (PulseAudio), pw-play (PipeWire)
    2. Raspberry Pi GPIO: Buzzer qua GPIO pin (nếu có phần cứng và thư viện RPi.GPIO / gpiozero)
    3. macOS: afplay
    4. Dự phòng toàn diện (Fallback): Terminal Bell (\\a) & logging, bảo đảm không bao giờ gây crash
       nếu chạy trong môi trường headless container không có card âm thanh vật lý.
    """

    def __init__(
        self,
        sound_file: Optional[str] = None,
        duration: float = settings.ALARM_DURATION_SEC,
        cooldown: float = settings.ALARM_COOLDOWN_SEC,
        enable_sound: bool = settings.ENABLE_AUDIO_ALARM,
        gpio_pin: Optional[int] = settings.BUZZER_GPIO_PIN
    ):
        self.duration = duration
        self.cooldown = cooldown
        self.enable_sound = enable_sound
        self.gpio_pin = gpio_pin
        
        self.last_triggered_time = 0.0
        self.is_playing = False
        self._lock = threading.Lock()
        
        # Đường dẫn file âm thanh cảnh báo
        self.sound_file = sound_file or os.path.join(os.path.dirname(__file__), "alarm_siren.wav")
        self._ensure_sound_file()
        
        # Khởi tạo GPIO nếu có trên Raspberry Pi
        self._gpio_buzzer = None
        if self.gpio_pin is not None:
            self._init_gpio()

    def _ensure_sound_file(self):
        """Tạo file âm thanh còi báo động WAV tần số cao (dual-tone emergency siren) nếu chưa có."""
        try:
            if not os.path.exists(self.sound_file):
                self._generate_siren_wav(self.sound_file, duration_sec=self.duration)
                print(f"✓ [Edge Audio] Đã tổng hợp file âm thanh còi báo động: {self.sound_file}")
        except Exception as e:
            print(f"⚠️ [Edge Audio] Không thể tạo file wav ({e}), sẽ dùng còi terminal bell dự phòng.")

    @staticmethod
    def _generate_siren_wav(file_path: str, duration_sec: float = 2.5, sample_rate: int = 22050):
        """
        Sinh file WAV chuẩn dual-tone siren (960Hz - 1440Hz biến điệu) bằng thư viện chuẩn của Python.
        Không cần bất kỳ dependency bên ngoài nào (như pydub, scipy, numpy).
        """
        num_samples = int(duration_sec * sample_rate)
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        
        with wave.open(file_path, "w") as wav_file:
            wav_file.setnchannels(1)        # Mono
            wav_file.setsampwidth(2)        # 16-bit
            wav_file.setframerate(sample_rate)
            
            raw_data = bytearray()
            # Tần số quét lượn từ 900Hz lên 1400Hz theo chu kỳ 0.4s để tạo tiếng còi cấp cứu gấp gáp
            cycle_samples = int(0.4 * sample_rate)
            phase = 0.0
            
            for i in range(num_samples):
                t_cycle = (i % cycle_samples) / cycle_samples
                # Tần số biến đổi hình sin giữa 900Hz và 1400Hz
                freq = 900.0 + 500.0 * (0.5 * (1.0 + math.sin(2.0 * math.pi * t_cycle)))
                
                # Tăng góc pha
                phase += 2.0 * math.pi * freq / sample_rate
                # Âm lượng ngắt quãng (beep pulse) mỗi 0.8s
                pulse_env = 1.0 if (i % int(0.8 * sample_rate)) < int(0.6 * sample_rate) else 0.2
                
                # Giá trị mẫu 16-bit signed integer (-32768 đến 32767)
                sample_val = int(32767.0 * 0.8 * pulse_env * math.sin(phase))
                sample_val = max(-32768, min(32767, sample_val))
                raw_data.extend(struct.pack("<h", sample_val))
                
            wav_file.writeframes(raw_data)

    def _init_gpio(self):
        """Khởi tạo chân GPIO cho còi buzzer vật lý trên Raspberry Pi (nếu có)."""
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.gpio_pin, GPIO.OUT)
            self._gpio_buzzer = GPIO
            print(f"✓ [Edge Audio] Đã kích hoạt GPIO Buzzer trên chân BCM {self.gpio_pin}")
        except Exception:
            try:
                from gpiozero import Buzzer
                self._gpio_buzzer = Buzzer(self.gpio_pin)
                print(f"✓ [Edge Audio] Đã kích hoạt gpiozero Buzzer trên chân {self.gpio_pin}")
            except Exception as e:
                # Không phải phần cứng Raspberry Pi hoặc thiếu driver, bỏ qua an toàn
                self._gpio_buzzer = None

    def trigger(self, event_id: str = "", score: float = 0.0) -> bool:
        """
        Kích hoạt cảnh báo âm thanh bất đồng bộ (Non-blocking).
        Đảm bảo không nghẽn vòng lặp suy luận AI của camera.
        """
        if not self.enable_sound:
            return False

        now = time.time()
        with self._lock:
            if self.is_playing:
                return False
            if now - self.last_triggered_time < self.cooldown:
                return False
            self.last_triggered_time = now
            self.is_playing = True

        # Chạy trong background daemon thread để không giật frame camera
        thread = threading.Thread(
            target=self._run_alarm_worker,
            args=(event_id, score),
            daemon=True
        )
        thread.start()
        return True

    def _run_alarm_worker(self, event_id: str, score: float):
        """Worker thực thi chuỗi âm thanh báo động."""
        try:
            print(f"\n=======================================================")
            print(f"🔊🔊 [EDGE AUDIO ALARM] PHÁT CẢNH BÁO ÂM THANH TẠI CHỖ!")
            print(f"    Sự kiện: {event_id or 'FALL_DETECTED'}")
            print(f"    Điểm Anomaly: {score:.4f}")
            print(f"=======================================================\n")

            # 1. Kích hoạt còi vật lý GPIO (nếu trên Raspberry Pi)
            if self._gpio_buzzer is not None:
                self._buzz_gpio()

            # 2. Phát âm thanh qua loa vật lý (ALSA / PulseAudio / macOS)
            played_audio = self._play_system_audio()

            # 3. Kêu chuông Terminal Bell (ASCII \a) dự phòng nếu không có loa/card âm thanh
            if not played_audio:
                self._sound_terminal_bell()

        except Exception as e:
            print(f"⚠️ [Edge Audio Error]: {e}")
        finally:
            with self._lock:
                self.is_playing = False

    def _play_system_audio(self) -> bool:
        """Thử các công cụ phát âm thanh hệ thống phổ biến."""
        if not os.path.exists(self.sound_file):
            return False

        # Danh sách player theo thứ tự ưu tiên
        players = []
        if sys.platform == "darwin":
            players = [["afplay", self.sound_file]]
        else: # Linux / Raspberry Pi OS / Container
            players = [
                ["aplay", "-q", self.sound_file],
                ["paplay", self.sound_file],
                ["pw-play", self.sound_file],
                ["play", "-q", self.sound_file]
            ]

        for cmd in players:
            player_bin = cmd[0]
            if shutil.which(player_bin):
                try:
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=self.duration + 1.0
                    )
                    if proc.returncode == 0:
                        return True
                except Exception:
                    continue

        return False

    def _buzz_gpio(self):
        """Nháy còi buzzer GPIO tần số cảnh báo."""
        try:
            if hasattr(self._gpio_buzzer, "beep"):
                # gpiozero Buzzer
                self._gpio_buzzer.beep(on_time=0.2, off_time=0.1, n=4, background=False)
            elif hasattr(self._gpio_buzzer, "output"):
                # RPi.GPIO
                for _ in range(4):
                    self._gpio_buzzer.output(self.gpio_pin, True)
                    time.sleep(0.15)
                    self._gpio_buzzer.output(self.gpio_pin, False)
                    time.sleep(0.1)
        except Exception as e:
            print(f"⚠️ [Edge GPIO Buzzer Error]: {e}")

    def _sound_terminal_bell(self):
        """Phát tiếng bíp bằng ký tự Terminal Bell (ASCII 7: \a) dự phòng."""
        try:
            sys.stdout.write("\a\a\a\n")
            sys.stdout.flush()
        except Exception:
            pass
