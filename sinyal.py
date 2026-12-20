import os
import pandas as pd
import requests
import yfinance as yf

TOKEN = os.environ["TG_TOKEN"]
CHAT = os.environ["TG_CHAT_ID"]
SIMBOL = "GC=F"
MIN_SKOR = 80        # di bawah 70 = No Trade, 80 = High Quality
JENDELA_MENIT = 6    # kirim hanya jika candle M5 baru saja close
FILE_TERAKHIR = "last.txt"  # penanda sinyal terakhir (anti kirim ganda)

# nama pola untuk SELL (logika SELL memakai harga yang dicermin)
PETA_SELL = {
    "Bullish Engulfing": "Bearish Engulfing",
    "Hammer / Pin Bar": "Shooting Star / Pin Bar",
    "Morning Star": "Evening Star",
    "Bullish Rejection": "Bearish Rejection",
    "Bullish Momentum": "Bearish Momentum",
}


def kirim(teks):
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT, "text": teks},
        timeout=30,
    )
    r.raise_for_status()  # gagal kirim = workflow merah, bukan diam


def ambil(interval, period):
    df = yf.download(SIMBOL, interval=interval, period=period,
                     progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True)
    if len(df) < 300:
        raise SystemExit(f"Data {interval} kurang: {len(df)} candle")
    return df.iloc[:-1]  # buang candle yang masih berjalan (anti repaint)


def balik(df):
    # cermin harga: logika BUY dipakai ulang untuk SELL
    return pd.DataFrame({"Open": -df["Open"], "High": -df["Low"],
                         "Low": -df["High"], "Close": -df["Close"]})


def tambah(df):
    df = df.copy()
    for n in (8, 21, 125):
        df[f"e{n}"] = df["Close"].ewm(span=n, adjust=False).mean()
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    m = df["Close"].rolling(20).mean()
    sd = df["Close"].rolling(20).std(ddof=0)
    df["bb_u"] = m + 2 * sd
    return df


def pivot(df, n=3):
    # swing hanya diakui setelah n candle konfirmasi (tanpa data masa depan)
    h, l = df["High"].values, df["Low"].values
    hi, lo = [], []
    for i in range(n, len(df) - n):
        if h[i] == h[i - n:i + n + 1].max():
            hi.append((i, h[i]))
        if l[i] == l[i - n:i + n + 1].min():
            lo.append((i, l[i]))
    return hi, lo


def pola(df):
    c1, c2, c3 = df.iloc[-3], df.iloc[-2], df.iloc[-1]
    rng = c3.High - c3.Low
    if rng <= 0:
        return None
    body = abs(c3.Close - c3.Open)
    atas = c3.High - max(c3.Open, c3.Close)
    bawah = min(c3.Open, c3.Close) - c3.Low
    if (c3.Close > c3.Open and c2.Close < c2.Open
            and c3.Close >= c2.Open and c3.Open <= c2.Close):
        return "Bullish Engulfing"
    if bawah >= 2 * body and bawah >= 0.55 * rng and atas <= 0.2 * rng:
        return "Hammer / Pin Bar"
    b1 = abs(c1.Close - c1.Open)
    if (c1.Close < c1.Open and b1 >= 0.5 * (c1.High - c1.Low)
            and abs(c2.Close - c2.Open) <= 0.3 * b1
            and c3.Close > c3.Open and c3.Close > (c1.Open + c1.Close) / 2):
        return "Morning Star"
    if bawah >= 0.5 * rng and c3.Close >= c3.Low + 0.6 * rng:
        return "Bullish Rejection"
    if c3.Close > c3.Open and body >= 0.6 * rng and body >= 0.5 * c3.atr:
        return "Bullish Momentum"
    return None


def nilai(h1, m15, m5):
    a, b, c = h1.iloc[-1], m15.iloc[-1], m5.iloc[-1]

    def sejajar(x):
        return bool(x.Close > x.e125 and x.e8 > x.e21 > x.e125)

    ok_h1, ok_m15 = sejajar(a), sejajar(b)

    w = m15.iloc[-8:]
    pullback = bool((w.Low <= w.e21 + 0.3 * w.atr).any()
                    and (w.Close > w.e125).all() and b.Close > b.e21)

    seg = m15.iloc[-200:]
    hi, lo = pivot(seg)
    struktur = (len(hi) >= 2 and len(lo) >= 2
                and hi[-1][1] > hi[-2][1] and lo[-1][1] > lo[-2][1])
    sup = [p for i, p in lo if i < len(seg) - 8]
    snr = any(abs(w.Low.min() - p) <= 0.5 * b.atr for p in sup)

    p = pola(m5)
    med = m15["atr"].iloc[-100:].median()
    vol = 0.7 * med <= b.atr <= 2.5 * med

    poin = [
        ("EMA H1", 10 if ok_h1 else 0, 10),
        ("EMA M15", 10 if ok_m15 else 0, 10),
        ("Struktur pasar", 15 if struktur else 0, 15),
        ("Support/Resistance", 15 if snr else 0, 15),
        ("Pullback", 15 if pullback else 0, 15),
        ("Candlestick", 15 if p else 0, 15),
        ("Bollinger", 5 if b.Close < b.bb_u else 0, 5),
        ("Konfirmasi M5", 10 if c.Close > c.e21 else 0, 10),
        ("ATR/volatilitas", 5 if vol else 0, 5),
    ]
    return {
        "wajib": ok_h1 and ok_m15 and pullback and p is not None,
        "skor": sum(x[1] for x in poin),
        "poin": poin,
        "pola": p,
        "atr": float(b.atr),
    }


def pesan(arah, r, harga):
    s = r["skor"]
    kat = "Strong" if s >= 90 else "High Quality" if s >= 80 else "Moderate"
    risk = 1.5 * r["atr"]
    sl = harga - risk if arah == "BUY" else harga + risk
    tp = harga + 2 * risk if arah == "BUY" else harga - 2 * risk
    nama_pola = PETA_SELL.get(r["pola"], r["pola"]) if arah == "SELL" else r["pola"]
    rinci = "\n".join(f"- {n}: {x}/{m}" for n, x, m in r["poin"])
    return (f"SINYAL XAU {arah} ({kat}, skor {s}/100)\n"
            f"Pola M5: {nama_pola}\n"
            f"Harga: {harga:.2f}\n"
            f"SL: {sl:.2f} (jarak {risk:.2f})\n"
            f"TP: {tp:.2f} (jarak {2 * risk:.2f}, RR 1:2)\n\n"
            f"{rinci}\n\n"
            "Data GC=F, bisa beda dari XAUUSD broker. Cek chart dulu.")


def baca_terakhir():
    if os.path.exists(FILE_TERAKHIR):
        with open(FILE_TERAKHIR) as f:
            return f.read().strip()
    return ""


def simpan_terakhir(kunci):
    with open(FILE_TERAKHIR, "w") as f:
        f.write(kunci)


raw = {"h1": ambil("1h", "60d"), "m15": ambil("15m", "30d"),
       "m5": ambil("5m", "30d")}
harga = float(raw["m5"]["Close"].iloc[-1])
akhir = raw["m5"].index[-1] + pd.Timedelta(minutes=5)
umur = (pd.Timestamp.now(tz="UTC") - akhir).total_seconds() / 60
manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
terakhir = baca_terakhir()

ringkas = []
for arah in ("BUY", "SELL"):
    d = {k: (v if arah == "BUY" else balik(v)) for k, v in raw.items()}
    r = nilai(tambah(d["h1"]), tambah(d["m15"]), tambah(d["m5"]))
    ringkas.append(f"{arah}: skor {r['skor']}, syarat wajib "
                   f"{'OK' if r['wajib'] else 'belum'}")
    kunci = f"{arah}|{raw['m5'].index[-1]}"
    if (r["wajib"] and r["skor"] >= MIN_SKOR and umur <= JENDELA_MENIT
            and kunci != terakhir):
        kirim(pesan(arah, r, harga))
        simpan_terakhir(kunci)

print("\n".join(ringkas), f"| umur candle M5: {umur:.1f} menit")
if manual:
    kirim("Bot aktif\nHarga: %.2f\n%s" % (harga, "\n".join(ringkas)))
