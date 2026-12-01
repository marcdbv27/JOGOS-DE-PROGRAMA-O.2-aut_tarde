# GERADOR DE ÁUDIO (opcional: o jogo NÃO precisa deste arquivo para rodar)
# Este script em Python cria os arquivos .wav da pasta audio/.
# Som é uma lista de números (a onda). Cada instrumento aqui é uma fórmula:
#   sax() e trumpet() -> somam várias ondas de seno (harmônicas) + vibrato
#   bass() e pluck()  -> notas curtas que vão sumindo
#   kick(), snare(), hat() -> bateria feita de ruído e ondas graves
#   musica()  -> junta melodia, baixo, harpa e bateria em 16 compassos
#   efeitos() -> trompetes, abertura, cliques, explosão, etc.
# Para ouvir mudanças: altere uma nota/número, rode "python gerar_audio.py" e abra o jogo.
# Gera todos os sons do NEON FACTORY (sintetizados por código). Precisa de numpy e scipy.
# Uso: python gerar_audio.py   -> cria os .wav na pasta ../audio
import os, wave
import numpy as np
from scipy.signal import lfilter

SR = 44100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audio")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(7)


def midi(m): return 440.0 * 2 ** ((m - 69) / 12)
def T(d): return np.arange(int(d * SR)) / SR
def lp(x, a): return lfilter([a], [1, -(1 - a)], x)
def hp(x, a): return x - lp(x, a)


def echo(x, delay=0.13, gain=0.35, reps=3):
    out = np.concatenate([x, np.zeros(int(delay * SR * reps) + 10)])
    for r in range(1, reps + 1):
        d = int(delay * SR * r)
        out[d:d + len(x)] += x * (gain ** r)
    return out


def save(name, x, peak=0.9):
    x = np.nan_to_num(x)
    x = x / max(1e-9, np.max(np.abs(x))) * peak
    with wave.open(os.path.join(OUT, name + ".wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    print(f"{name}.wav  {len(x) / SR:.2f}s")


# ---------------------------------------------------------------- instrumentos
def sax(m, dur, vib=0.4, vol=1.0):
    t = T(dur); n = len(t)
    scoop = 2 ** (-0.6 / 12 * np.exp(-t / 0.05))
    depth = vib * np.clip((t - 0.12) / 0.3, 0, 1)
    f = midi(m) * scoop * (1 + 0.013 * depth * np.sin(2 * np.pi * 5.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    amps = [1, .5, .75, .28, .42, .17, .24, .1, .13, .06, .07]
    y = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(amps)) / 2.5
    y = np.tanh(1.5 * y)                      # "rouquidão" da palheta
    env = np.clip(t / 0.025, 0, 1) * np.clip((dur - t) / 0.05, 0, 1) * (0.9 + 0.1 * np.clip(t / 0.2, 0, 1))
    breath = lp(rng.normal(size=n), 0.35) * (0.05 + 0.25 * np.exp(-t / 0.12)) * env
    return vol * 0.5 * (y * env + breath)


def trumpet(m, dur, droop=0.0, wah=False, vib=0.4, vol=1.0):
    t = T(dur)
    env = np.clip(t / 0.03, 0, 1) * np.clip((dur - t) / 0.06, 0, 1)
    bright = env.copy()
    if wah:
        bright *= 0.25 + 0.75 * np.sin(np.pi * np.clip(t / dur, 0, 1))
    scoop = 2 ** (-1.0 / 12 * np.exp(-t / 0.04))
    fd = 2 ** (-droop / 12 * (t / dur) ** 2)
    depth = vib * np.clip((t - 0.15) / 0.3, 0, 1)
    f = midi(m) * scoop * fd * (1 + 0.012 * depth * np.sin(2 * np.pi * 5.8 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum((1 / k ** 0.7) * np.sin(k * ph) * bright ** (0.35 * (k - 1)) for k in range(1, 13)) / 3.5
    return vol * 0.6 * y * env


def bass(m, dur):
    t = T(dur); ph = 2 * np.pi * midi(m) * t
    y = np.sin(ph) + 0.5 * np.sin(2 * ph) * np.exp(-t / 0.15) + 0.25 * np.sin(3 * ph) * np.exp(-t / 0.08)
    env = np.clip(t / 0.005, 0, 1) * np.exp(-t / (dur * 0.9)) * np.clip((dur - t) / 0.02, 0, 1)
    return y * env * 0.5


def pluck(m, dur=0.25, decay=0.09):
    t = T(dur); ph = 2 * np.pi * midi(m) * t
    y = np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)
    return y * np.clip(t / 0.004, 0, 1) * np.exp(-t / decay)


def synth(m, dur, vol=1.0, decay=0.6):
    t = T(dur); y = 0
    for d in (-0.006, 0, 0.006):
        ph = 2 * np.pi * midi(m) * (1 + d) * t
        y = y + sum(np.sin(k * ph) / k for k in range(1, 9))
    env = np.clip(t / 0.01, 0, 1) * np.exp(-t / (dur * decay)) * np.clip((dur - t) / 0.03, 0, 1)
    return vol * 0.25 * y * env


def kick():
    t = T(0.22); f = 45 + 110 * np.exp(-t / 0.03)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08)


def snare():
    t = T(0.2); n = hp(rng.normal(size=len(t)), 0.3) * np.exp(-t / 0.05)
    return 0.7 * n + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04)


def hat():
    t = T(0.05); return hp(rng.normal(size=len(t)), 0.15) * np.exp(-t / 0.012)


# ---------------------------------------------------------------- música
def musica():
    BPM = 144; E = 60 / BPM / 2; BARS = 16
    N = int(round(BARS * 8 * E * SR))
    buf = np.zeros(N)

    def add(ts, x, g=1.0):                      # soma com "dobra" no fim, para o loop ficar contínuo
        i = int(ts * SR); idx = (np.arange(len(x)) + i) % N
        buf[idx] += x * g

    def at(e): return (e + (0.10 if int(e) % 2 == 1 else 0.0)) * E   # leve swing

    # melodia original (nota MIDI, duração em colcheias); None = pausa
    mel = [
        [(76,1),(76,1),(81,2),(76,1),(72,1),(74,1),(76,1)],
        [(74,2),(71,1),(67,1),(71,2),(74,2)],
        [(72,1),(72,1),(77,2),(72,1),(69,1),(72,2)],
        [(71,1),(68,1),(71,2),(76,4)],
        [(76,1),(76,1),(81,2),(83,1),(81,1),(76,2)],
        [(79,2),(74,1),(71,1),(74,2),(79,2)],
        [(77,1),(76,1),(77,1),(79,1),(81,2),(77,2)],
        [(76,1),(71,1),(68,1),(71,1),(76,4)],
        [(74,2),(77,2),(81,2),(77,2)],
        [(79,1),(77,1),(74,2),(77,1),(74,1),(72,1),(74,1)],
        [(72,2),(76,2),(81,2),(76,2)],
        [(79,1),(76,1),(72,2),(76,1),(72,1),(71,1),(72,1)],
        [(77,2),(81,2),(84,2),(81,2)],
        [(83,1),(81,1),(79,2),(74,2),(71,2)],
        [(81,1),(76,1),(81,1),(76,1),(84,1),(81,1),(76,2)],
        [(80,1),(76,1),(71,1),(76,1),(80,2),(None,2)],
    ]
    roots = [45, 43, 41, 40, 45, 43, 41, 40, 38, 38, 45, 45, 41, 43, 45, 40]
    chords = {45: [57, 60, 64], 43: [55, 59, 62], 41: [53, 57, 60], 40: [52, 56, 59], 38: [50, 53, 57]}

    kk, sn, ht = kick(), snare(), hat()
    for b in range(BARS):
        e0 = b * 8
        # melodia no sax
        pos = 0
        for p, ln in mel[b]:
            if p is not None:
                add(at(e0 + pos), sax(p, ln * E * 0.96, vib=0.9 if ln >= 4 else 0.3), 0.75)
            pos += ln
        # baixo
        for pe, off in {0: 0, 2: 12, 4: 0, 6: 12, 7: 7}.items():
            add(at(e0 + pe), bass(roots[b] + off, E * 0.9), 0.55)
        # harpa/arpejo
        ch = chords[roots[b]]
        for s in range(16):
            tt = ((e0 * 2 + s) * 0.5 + (0.10 if ((s // 2) % 2 == 1) else 0.0)) * E
            add(tt, pluck(ch[[0, 1, 2, 1][s % 4]] + 12, 0.25), 0.12)
        # bateria
        for e in (0, 4) + ((7,) if b % 2 else ()):
            add(at(e0 + e), kk, 0.55)
        for e in (2, 6):
            add(at(e0 + e), sn, 0.3)
        for e in range(8):
            add(at(e0 + e), ht, 0.09 + (0.04 if e % 2 == 0 else 0))
    buf = np.tanh(buf * 1.3)
    save("musica", buf, 0.85)


# ---------------------------------------------------------------- efeitos
def efeitos():
    # trompete triste: perder uma vida
    g = np.zeros(int(0.1 * SR))
    x = np.concatenate([trumpet(67, 0.16), g, trumpet(62, 0.75, droop=2.5, wah=True, vib=0.8)])
    save("trompete_vida", echo(x, 0.1, 0.25, 2))
    # trompete triste: fim de jogo
    g = np.zeros(int(0.06 * SR))
    x = np.concatenate([trumpet(67, 0.22), g, trumpet(66, 0.22), g, trumpet(65, 0.22), g,
                        trumpet(64, 1.1, droop=3.5, wah=True, vib=1.0)])
    save("trompete_gameover", echo(x, 0.12, 0.3, 3))

    # som de entrada (abertura do jogo)
    notas = [57, 60, 64, 69, 72, 76, 81, 84]
    out = np.zeros(int(3.2 * SR))
    sw = lp(rng.normal(size=int(0.6 * SR)), 0.05) * np.linspace(0, 1, int(0.6 * SR)) ** 2 * 0.5
    out[:len(sw)] += sw
    for i, m in enumerate(notas):
        s = synth(m, 0.4, 0.8); st = int((0.1 + i * 0.075) * SR); out[st:st + len(s)] += s
    for m in (69, 72, 76, 81):
        s = synth(m, 1.8, 0.9, decay=0.7); st = int(0.75 * SR); out[st:st + len(s)] += s
    s = sax(69, 1.6, vib=0.9, vol=1.2); st = int(0.75 * SR); out[st:st + len(s)] += s * 0.8
    save("entrada", echo(out, 0.16, 0.3, 3))

    # clique de INICIAR
    out = np.zeros(int(0.7 * SR))
    for m, st, d in ((76, 0.0, 0.1), (88, 0.08, 0.35)):
        s = synth(m, d, 1.0, decay=0.5); i = int(st * SR); out[i:i + len(s)] += s
    k = kick() * 0.8; out[:len(k)] += k[:len(out)]
    save("iniciar", out)

    # pistão (sempre que aperta uma tecla)
    t = T(0.14)
    x = hp(rng.normal(size=len(t)), 0.2) * np.exp(-t / 0.03) * 0.5 + np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.05)
    save("pistao", x)
    # acerto
    out = np.zeros(int(0.4 * SR))
    for m, st in ((81, 0.0), (88, 0.06)):
        s = pluck(m, 0.3, 0.12) + 0.5 * pluck(m + 12, 0.3, 0.08); i = int(st * SR); out[i:i + len(s)] += s
    save("acerto", out)
    # erro
    t = T(0.25)
    sq = np.sign(np.sin(2 * np.pi * np.cumsum(120 - 40 * t / 0.25) / SR))
    save("erro", lp(sq, 0.25) * (1 + 0.5 * np.sin(2 * np.pi * 30 * t)) * np.clip((0.25 - t) / 0.05, 0, 1))
    # explosão de bomba
    t = T(1.0)
    ruido = lp(rng.normal(size=len(t)), 0.12) * np.exp(-t / 0.28)
    boom = np.sin(2 * np.pi * np.cumsum(30 + 90 * np.exp(-t / 0.08)) / SR) * np.exp(-t / 0.3)
    save("explosao", ruido * 1.2 + boom)
    # desarmar bomba
    t = T(0.3)
    f = 500 + 1500 * (t / 0.3) ** 1.5
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15) + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR) * np.exp(-t / 0.1)
    save("desarmar", x)
    # marco de combo
    out = np.zeros(int(0.7 * SR))
    for i, m in enumerate((76, 79, 83, 88)):
        s = pluck(m, 0.4, 0.15) + 0.5 * pluck(m + 12, 0.4, 0.1); st = int(i * 0.07 * SR); out[st:st + len(s)] += s
    save("combo", echo(out, 0.1, 0.3, 2))


if __name__ == "__main__":
    efeitos()
    musica()
