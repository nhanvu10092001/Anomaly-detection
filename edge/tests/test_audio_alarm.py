import os
import time
import tempfile
import pytest
from edge.audio_alarm import EdgeAudioAlarm

def test_audio_alarm_initialization():
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "test_siren.wav")
        alarm = EdgeAudioAlarm(sound_file=wav_path, duration=0.2, cooldown=0.5)
        
        assert os.path.exists(wav_path)
        assert os.path.getsize(wav_path) > 0
        assert alarm.enable_sound is True

def test_audio_alarm_trigger_and_cooldown():
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "test_siren.wav")
        alarm = EdgeAudioAlarm(sound_file=wav_path, duration=0.2, cooldown=0.5)
        
        # Lần 1: trigger thành công
        triggered_1 = alarm.trigger(event_id="evt_01", score=0.08)
        assert triggered_1 is True
        
        # Lần 2 (ngay lập tức trong cooldown): bị chặn để tránh spam
        triggered_2 = alarm.trigger(event_id="evt_02", score=0.09)
        assert triggered_2 is False
        
        # Đợi worker hoàn tất và hết cooldown
        for _ in range(20):
            if not alarm.is_playing and (time.time() - alarm.last_triggered_time >= 0.5):
                break
            time.sleep(0.1)
            
        triggered_3 = alarm.trigger(event_id="evt_03", score=0.10)
        assert triggered_3 is True

def test_audio_alarm_disabled():
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "test_siren.wav")
        alarm = EdgeAudioAlarm(sound_file=wav_path, duration=0.2, enable_sound=False)
        assert alarm.trigger(event_id="evt_off", score=0.05) is False

def test_audio_alarm_safe_fallback_no_crash(monkeypatch):
    """Đảm bảo trong container không có card âm thanh / binary player thì không bao giờ crash."""
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "test_siren.wav")
        alarm = EdgeAudioAlarm(sound_file=wav_path, duration=0.1, cooldown=0.1)
        
        # Giả lập không tìm thấy binary nào
        monkeypatch.setattr("shutil.which", lambda cmd: None)
        assert alarm._play_system_audio() is False
        
        # Chạy trigger và verify không có ngoại lệ
        alarm.trigger(event_id="evt_fallback", score=0.12)
        time.sleep(0.2)
