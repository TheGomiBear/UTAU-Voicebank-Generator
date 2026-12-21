import os
import wave
import numpy as np
import parselmouth
from scipy.io import wavfile
from scipy.signal import stft, istft, resample

INPUT_WAV = "reference_singing.wav"
BANK_NAME = "vb"
TARGET_SR = 44100

BASE_VOWEL_FORMANTS = {
    "aa": (730, 1090),
    "ae": (660, 1720),
    "ah": (640, 1190),
    "ao": (570, 840),
    "eh": (530, 1840),
    "er": (490, 1350),
    "ih": (390, 1990),
    "iy": (270, 2290),
    "uh": (440, 1020),
    "uw": (300, 870),
}

DIPHTHONGS = {
    "ay": ("aa", "iy"),
    "aw": ("aa", "uw"),
    "ey": ("eh", "iy"),
    "ow": ("ao", "uw"),
    "oy": ("ao", "iy"),
}

CONSONANT_PROFILES = {
    "p":  ("plosive",   1800, False, 0.055),
    "b":  ("plosive",   1200, True,  0.055),
    "t":  ("plosive",   3800, False, 0.055),
    "d":  ("plosive",   2800, True,  0.055),
    "k":  ("plosive",   2400, False, 0.065),
    "g":  ("plosive",   1900, True,  0.065),
    "f":  ("fricative", 4200, False, 0.085),
    "v":  ("fricative", 3200, True,  0.080),
    "th": ("fricative", 4600, False, 0.085),
    "dh": ("fricative", 3400, True,  0.080),
    "s":  ("fricative", 6800, False, 0.095),
    "z":  ("fricative", 5800, True,  0.090),
    "sh": ("fricative", 4100, False, 0.095),
    "zh": ("fricative", 3800, True,  0.090),
    "ch": ("affricate", 4300, False, 0.085),
    "jh": ("affricate", 3700, True,  0.085),
    "hh": ("fricative", 2500, False, 0.075),
    "m":  ("nasal",     650,  True,  0.075),
    "n":  ("nasal",     850,  True,  0.075),
    "ng": ("nasal",     1050, True,  0.080),
    "l":  ("liquid",    1150, True,  0.075),
    "r":  ("liquid",    1350, True,  0.075),
    "w":  ("glide",     700,  True,  0.075),
    "y":  ("glide",     2100, True,  0.075),
}

def analyze_and_harvest(wav_path):
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32) / (np.max(np.abs(data)) + 1e-6)
    if sr != TARGET_SR:
        data = resample(data, int(len(data) * TARGET_SR / sr))

    snd = parselmouth.Sound(data, sampling_frequency=TARGET_SR)
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=650.0)
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=6000.0)

    duration = snd.get_total_duration()
    voiced_frames = []
    unvoiced_frames = []

    for t in np.arange(0.05, duration - 0.12, 0.02):
        idx = int(t * TARGET_SR)
        seg = data[idx : idx + int(0.10 * TARGET_SR)]
        rms = float(np.sqrt(np.mean(seg**2)))
        if rms < 0.06:
            continue

        f0 = pitch.get_value_at_time(t)
        f0_prev = pitch.get_value_at_time(t - 0.02)
        f0_next = pitch.get_value_at_time(t + 0.02)
        f1 = formant.get_value_at_time(1, t)
        f2 = formant.get_value_at_time(2, t)

        mid = seg[len(seg)//4 : 3*len(seg)//4]
        c = np.correlate(mid, mid, mode="full")
        c = c[len(c)//2:]
        min_lag, max_lag = int(TARGET_SR / 650), int(TARGET_SR / 85)
        clarity = float(np.max(c[min_lag:max_lag]) / (c[0] + 1e-6))

        freqs = np.fft.rfftfreq(len(seg), 1.0 / TARGET_SR)
        mag = np.abs(np.fft.rfft(seg)) + 1e-8
        centroid = float(np.sum(freqs * mag) / np.sum(mag))

        if (not np.isnan(f0) and 180.0 <= f0 <= 380.0 and not np.isnan(f0_prev) and not np.isnan(f0_next)
                and abs(f0 - f0_prev) < 12.0 and abs(f0 - f0_next) < 12.0
                and clarity > 0.78 and not np.isnan(f1) and not np.isnan(f2) and f1 > 200):
            period = int(round(TARGET_SR / f0))
            voiced_frames.append({
                "t": t, "idx": idx, "rms": rms, "f0": f0, "clarity": clarity,
                "period": period, "f1": float(f1), "f2": float(f2),
                "centroid": centroid
            })
        elif rms > 0.05 and clarity < 0.45:
            unvoiced_frames.append({
                "t": t, "idx": idx, "rms": rms, "centroid": centroid
            })

    if not voiced_frames:
        raise ValueError("No rock-steady voiced frames found! Try a slightly longer acapella clip.")

    med_f1 = np.median([x["f1"] for x in voiced_frames])
    med_f2 = np.median([x["f2"] for x in voiced_frames])
    f1_scale = med_f1 / 500.0
    f2_scale = med_f2 / 1500.0
    print(f"Found {len(voiced_frames)} rock-steady pure vowel frames (F1 scale={f1_scale:.2f}x, F2 scale={f2_scale:.2f}x)")

    sustain_len = int(TARGET_SR * 0.70)
    vowel_clips = {}

    for v_key, (base_f1, base_f2) in BASE_VOWEL_FORMANTS.items():
        target_f1 = base_f1 * f1_scale
        target_f2 = base_f2 * f2_scale

        best = min(
            voiced_frames,
            key=lambda x: ((x["f1"] - target_f1) / 450.0)**2 + ((x["f2"] - target_f2) / 750.0)**2 - (x["clarity"] * 4.5)
        )
        print(f"  Vowel '{v_key}' -> {best['t']:.2f}s (clarity={best['clarity']:.2f}, F1={best['f1']:.0f}, F2={best['f2']:.0f})")

        period = max(16, best["period"])
        core_periods = max(5, int((0.032 * TARGET_SR) / period))
        core_len = core_periods * period
        center_idx = best["idx"] + int(0.05 * TARGET_SR) - (core_len // 2)
        center_idx = max(0, min(center_idx, len(data) - core_len - 1))

        raw_grain = data[center_idx : center_idx + core_len].copy()

        xfade = period * 2
        if xfade >= len(raw_grain) // 2:
            xfade = period

        nominal_step = len(raw_grain) - xfade
        search_rad = max(2, period // 2)
        best_step = nominal_step
        best_corr = -1e9
        head = raw_grain[:xfade]
        for cand_step in range(max(period, nominal_step - search_rad), min(len(raw_grain) - xfade, nominal_step + search_rad)):
            tail = raw_grain[cand_step : cand_step + xfade]
            c_val = float(np.dot(head, tail))
            if c_val > best_corr:
                best_corr = c_val
                best_step = cand_step

        step_len = best_step
        bed = np.zeros(sustain_len + len(raw_grain), dtype=np.float32)

        fade_in = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, xfade))
        fade_out = 1.0 - fade_in

        pos = 0
        while pos < sustain_len:
            chunk = raw_grain.copy()
            chunk[:xfade] *= fade_in
            chunk[-xfade:] *= fade_out
            bed[pos : pos + len(chunk)] += chunk
            pos += step_len

        bed = bed[:sustain_len]
        bed /= (np.max(np.abs(bed)) + 1e-6)
        vowel_clips[v_key] = bed

    vowel_clips["aa"] = vowel_clips["ah"].copy()
    vowel_clips["ae"] = vowel_clips["ah"].copy()
    vowel_clips["ih"] = vowel_clips["eh"].copy()
    vowel_clips["er"] = vowel_clips["eh"].copy()
    vowel_clips["uh"] = vowel_clips["eh"].copy()

    _, _, Z_ee = stft(vowel_clips["eh"], fs=TARGET_SR, nperseg=512)
    f_ax = np.linspace(0, TARGET_SR / 2, Z_ee.shape[0])
    ee_curve = (
        1.10 * np.exp(-0.5 * ((f_ax - 300.0) / 160.0) ** 2) +
        0.25 * np.exp(-0.5 * ((f_ax - 850.0) / 400.0) ** 2) +
        1.45 * np.exp(-0.5 * ((f_ax - 2350.0) / 420.0) ** 2) +
        0.15
    )
    _, clean_ee = istft(Z_ee * ee_curve[:, np.newaxis], fs=TARGET_SR, nperseg=512)
    clean_ee = clean_ee[:sustain_len]
    clean_ee /= (np.max(np.abs(clean_ee)) + 1e-6)
    vowel_clips["iy"] = clean_ee
    vowel_clips["ih"] = clean_ee.copy()

    for round_v, cutoff_hz in [("ao", 950.0), ("uw", 650.0)]:
        _, _, Zr = stft(vowel_clips["eh"], fs=TARGET_SR, nperseg=512)
        f_ax = np.linspace(0, TARGET_SR / 2, Zr.shape[0])
        warm_curve = 1.0 / (1.0 + (f_ax / cutoff_hz) ** 2)
        _, warm_y = istft(Zr * warm_curve[:, np.newaxis], fs=TARGET_SR, nperseg=512)
        warm_y = warm_y[:sustain_len]
        warm_y /= (np.max(np.abs(warm_y)) + 1e-6)
        vowel_clips[round_v] = warm_y

    target_f0 = float(np.median([x["f0"] for x in voiced_frames]))
    for v_key in list(vowel_clips.keys()):
        v_snd = parselmouth.Sound(vowel_clips[v_key], sampling_frequency=TARGET_SR)
        try:
            shifted = parselmouth.praat.call(v_snd, "Change gender", 75.0, 600.0, 1.0, target_f0, 0.0, 1.0)
            arr = shifted.values[0].astype(np.float32)
            if len(arr) >= sustain_len and not np.isnan(arr).any():
                arr = arr[:sustain_len]
                arr /= (np.max(np.abs(arr)) + 1e-6)
                vowel_clips[v_key] = arr
        except Exception:
            pass

    for d_key, (v_start, v_end) in DIPHTHONGS.items():
        a1 = vowel_clips[v_start]
        a2 = vowel_clips[v_end]
        env = np.ones(sustain_len, dtype=np.float32)
        g_start = int(sustain_len * 0.30)
        g_end = int(sustain_len * 0.75)
        env[:g_start] = 0.0
        env[g_start:g_end] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0, 1, g_end - g_start))
        blended = a1 * (1.0 - env) + a2 * env
        blended /= (np.max(np.abs(blended)) + 1e-6)
        vowel_clips[d_key] = blended

    consonant_clips = {}
    for c_key, (cat, target_cent, is_voiced, dur_sec) in CONSONANT_PROFILES.items():
        c_samples = int(TARGET_SR * dur_sec)
        if c_key == "y":
            raw_c = vowel_clips["iy"][:c_samples].copy()
        elif c_key == "w":
            raw_c = vowel_clips["uw"][:c_samples].copy()
        elif is_voiced:
            raw_c = vowel_clips["eh"][:c_samples].copy()
        elif unvoiced_frames:
            best_c = min(unvoiced_frames, key=lambda x: abs(x["centroid"] - target_cent) - x["rms"] * 800.0)
            raw_c = data[best_c["idx"] : best_c["idx"] + c_samples].copy()
            if len(raw_c) < c_samples:
                raw_c = np.pad(raw_c, (0, c_samples - len(raw_c)))
        else:
            quiet = min(voiced_frames, key=lambda x: x["rms"])
            raw_c = data[quiet["idx"] : quiet["idx"] + c_samples].copy()
            if len(raw_c) < c_samples:
                raw_c = np.pad(raw_c, (0, c_samples - len(raw_c)))

        if c_key not in ("y", "w"):
            _, _, Zc = stft(raw_c, fs=TARGET_SR, nperseg=256)
            f_c = np.linspace(0, TARGET_SR / 2, Zc.shape[0])
            bw_c = 650.0 if not is_voiced else 800.0
            band = np.exp(-0.5 * ((f_c - target_cent) / bw_c) ** 2) + (0.08 if is_voiced else 0.02)
            _, raw_c = istft(Zc * band[:, np.newaxis], fs=TARGET_SR, nperseg=256)
            raw_c = raw_c[:c_samples]

        if cat in ("plosive", "affricate"):
            # 't'/'p'/'k' get a sharp crisp click; 'g'/'b'/'d' get a deeper voiced punch
            gap = int(c_samples * (0.60 if not is_voiced else 0.50))
            raw_c[:gap] *= 0.005
            burst_len = c_samples - gap
            raw_c[gap:] *= np.linspace(1.8 if not is_voiced else 1.4, 0.4, burst_len)
        elif cat == "fricative" and not is_voiced:
            # 'f', 's', 'sh', 'th' get a smooth airy envelope so 'f' ("funny") doesn't pop like 'g'
            raw_c *= np.sin(np.linspace(0, np.pi, c_samples)) ** 0.7

        raw_c /= (np.max(np.abs(raw_c)) + 1e-6)
        consonant_clips[c_key] = raw_c

    return vowel_clips, consonant_clips

def mix_syllable(cons_lead, vowel_key, cons_trail, vowel_clips, consonant_clips):
    v_audio = vowel_clips[vowel_key][:int(TARGET_SR * 0.55)].copy() * 1.00
    xf = int(TARGET_SR * 0.012)

    out = v_audio
    if cons_lead:
        cat = CONSONANT_PROFILES[cons_lead][0]
        c1 = consonant_clips[cons_lead].copy() * 0.75
        if cat in ("plosive", "affricate"):
            gap = np.zeros(int(TARGET_SR * 0.015), dtype=np.float32)
            c1 = np.concatenate([gap, c1])

        if len(c1) > xf and len(out) > xf:
            fade = np.linspace(0, 1, xf)
            c1[-xf:] *= (1.0 - fade)
            out[:xf] *= fade
            out = np.concatenate([c1[:-xf], c1[-xf:] + out[:xf], out[xf:]])
        else:
            out = np.concatenate([c1, out])

    if cons_trail:
        c2 = consonant_clips[cons_trail].copy() * 0.70
        if len(c2) > xf and len(out) > xf:
            fade = np.linspace(0, 1, xf)
            out[-xf:] *= (1.0 - fade)
            c2[:xf] *= fade
            out = np.concatenate([out[:-xf], out[-xf:] + c2[:xf], c2[xf:]])
        else:
            out = np.concatenate([out, c2])

    edge = int(TARGET_SR * 0.015)
    if len(out) > edge * 2:
        out[:edge] *= np.linspace(0, 1, edge)
        out[-edge:] *= np.linspace(1, 0, edge)

    out /= (np.max(np.abs(out)) + 1e-6)
    return (out * 32767).astype(np.int16)

def save_wav(path, pcm):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if pcm is None or len(pcm) < 100 or np.isnan(pcm).any():
        pcm = np.zeros(int(TARGET_SR * 0.3), dtype=np.int16)
    pcm = np.asarray(pcm, dtype=np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())

def main():
    if not os.path.exists(INPUT_WAV):
        print(f"Error: Place '{INPUT_WAV}' in this folder first.")
        return

    os.makedirs(BANK_NAME, exist_ok=True)
    print("Scanning sample to harvest real vowels & consonants from your voice...")
    vowel_clips, consonant_clips = analyze_and_harvest(INPUT_WAV)

    oto_lines = []
    all_vowels = list(vowel_clips.keys())

    for v in all_vowels:
        fname = f"_{v}.wav"
        save_wav(os.path.join(BANK_NAME, fname), mix_syllable(None, v, None, vowel_clips, consonant_clips))
        oto_lines.append(f"{fname}={v},30,100,-80,45,35")
        oto_lines.append(f"{fname}=- {v},30,100,-80,45,35")
        oto_lines.append(f"{fname}={v} -,30,100,-60,45,35")

    for c in consonant_clips:
        cat, _, _, dur_sec = CONSONANT_PROFILES[c]
        c_ms = int(dur_sec * 1000) + (18 if cat in ("plosive", "affricate") else 0)
        for v in all_vowels:
            fname = f"{c}_{v}.wav"
            save_wav(os.path.join(BANK_NAME, fname), mix_syllable(c, v, None, vowel_clips, consonant_clips))
            # preutterance sits right at the end of the consonant so the vowel hits on the beat!
            oto_lines.append(f"{fname}={c} {v},10,{c_ms + 35},-80,{c_ms},{max(15, c_ms // 3)}")
            oto_lines.append(f"{fname}=- {c} {v},10,{c_ms + 35},-80,{c_ms},{max(15, c_ms // 3)}")

    for v in all_vowels:
        for c in consonant_clips:
            c_ms = int(CONSONANT_PROFILES[c][3] * 1000)
            fname = f"{v}_{c}.wav"
            save_wav(os.path.join(BANK_NAME, fname), mix_syllable(None, v, c, vowel_clips, consonant_clips))
            oto_lines.append(f"{fname}={v} {c},430,520,-15,{430 + 65},30")
            oto_lines.append(f"{fname}={v} {c} -,430,520,-10,{430 + 65},30")

    for c in consonant_clips:
        cat, _, _, dur_sec = CONSONANT_PROFILES[c]
        c_ms = int(dur_sec * 1000)
        fname = f"c_{c}.wav"

        raw_c = consonant_clips[c].copy()
        if cat in ("plosive", "affricate"):
            gap = np.zeros(int(TARGET_SR * 0.015), dtype=np.float32)
            raw_c = np.concatenate([gap, raw_c])
            c_ms += 15

        edge = min(int(TARGET_SR * 0.01), len(raw_c) // 3)
        if edge > 1:
            raw_c[:edge] *= np.linspace(0, 1, edge)
            raw_c[-edge:] *= np.linspace(1, 0, edge)

        raw_c /= (np.max(np.abs(raw_c)) + 1e-6)
        save_wav(os.path.join(BANK_NAME, fname), (raw_c * 32767).astype(np.int16))

        oto_lines.append(f"{fname}={c},5,{c_ms - 10},-5,{c_ms // 2},10")
        oto_lines.append(f"{fname}={c} -,5,{c_ms - 10},-5,{c_ms // 2},10")
        oto_lines.append(f"{fname}=- {c},5,{c_ms - 10},-5,{c_ms // 2},10")

    with open(os.path.join(BANK_NAME, "oto.ini"), "w", encoding="utf-8") as f:
        f.write("\n".join(oto_lines) + "\n")

    with open(os.path.join(BANK_NAME, "character.txt"), "w", encoding="utf-8") as f:
        f.write(f"name={BANK_NAME}\nauthor=author\n")

    with open(os.path.join(BANK_NAME, "character.yaml"), "w", encoding="utf-8") as f:
        f.write("default_phonemizer: OpenUtau.Plugin.Builtin.EnArpaPhonemizer\n")

    print(f"Done! Created '{BANK_NAME}/' with {len(oto_lines)} real-voice aliases.")

if __name__ == "__main__":
    main()