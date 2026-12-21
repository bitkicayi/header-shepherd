#!/usr/bin/env python3
"""
Tepside üst üste dizilmiş 2x5 SMD dişi header konnektörlerini fotoğraftan sayar.

Her işaretlenen bölgede script:
  1. koyu konnektör gövdelerini (Otsu eşiği) bulur, yığının sol/sağ kenarına
     doğru oturtup eğik/perspektifli şeridi düz bir şeride açar,
  2. şeridi konnektör genişliğine göre yan yana alt sütunlara böler,
  3. her alt sütunda konnektör adımını (bir konnektörün boyu) pin deseninin
     otokorelasyonundan, perspektif için kayan pencerelerle yerel olarak ölçer,
  4. yığın boyunu bu adıma bölerek adedi bulur ve her konnektörü görselde işaretler.
Kutuların çoğu enine çizilmişse (yığınlar yatay uzanıyorsa) resim önce 90° döndürülür.

Kullanım:
  # Etkileşimli: açılan pencerede her konnektör bloğunu (bir tepsi gözü, köşedeki
  # küçük yığın vb.) kutuya alın; her kutudan sonra ENTER/SPACE, bitince ESC.
  python3 konnektor_say.py IMG_0935.HEIC

  # Bölgeleri doğrudan vererek (x,y,genişlik,yükseklik — orijinal piksel):
  python3 konnektor_say.py IMG_0935.HEIC --roi 960,920,320,3600 --roi 2975,4110,280,300

Çıktı: terminalde bölge/sütun bazında adetler + toplam ve
       <resim>_sayim.jpg  (her sayılan konnektör numaralı; sınır çizgileri
       gerçek konnektör aralarına oturuyorsa sayım doğrudur).

Gereken paketler: pip install opencv-python numpy scipy pillow pillow-heif
"""
import argparse
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

GENISLIK_ORANI = 2.15   # konnektör genişliği / konnektör adımı (2x5 header, üstten)


# ---------------------------------------------------------------- yardımcılar
def resim_oku(yol):
    if yol.lower().endswith((".heic", ".heif")):
        import pillow_heif
        from PIL import Image, ImageOps
        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(yol)).convert("RGB")
        return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    im = cv2.imread(yol)
    if im is None:
        sys.exit(f"Resim okunamadı: {yol}")
    return im


def pin_haritasi(gri):
    """Parlak pinleri öne çıkaran top-hat haritası (0..1)."""
    th = cv2.morphologyEx(gri, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return th.astype(np.float32) / 255.0


def otokor(profil):
    p = profil - profil.mean()
    ac = np.correlate(p, p, "full")[len(p) - 1:]
    return ac / ac[0] if ac[0] > 0 else ac


def tepe_incelt(ac, t):
    if 0 < t < len(ac) - 1:
        a, b, c = ac[t - 1], ac[t], ac[t + 1]
        d = a - 2 * b + c
        if d != 0:
            return t + 0.5 * (a - c) / d
    return float(t)


def konnektor_adimi(profil, tahmin=None):
    """Satır profilinden konnektör adımını (piksel) bulur.
    Pin sıraları ~P/2 aralıklı olduğundan önce sıra aralığı p bulunur,
    sonra 2p civarındaki otokorelasyon tepesi (asıl konnektör periyodu) alınır."""
    ac = otokor(gaussian_filter1d(profil, 2))
    if tahmin is None:
        ust = max(12, len(ac) // 3)
        tep, _ = find_peaks(ac[8:ust], prominence=0.05)
        if len(tep) == 0:
            return None
        tep = tep + 8
        en = tep[np.argmax(ac[tep])]
        p = en
        for t in tep:  # en güçlü tepe aslında 2p ise yarısını sıra aralığı say
            if abs(t - en / 2) <= max(2, en * 0.1) and ac[t] > 0.5 * ac[en]:
                p = t
                break
        tahmin = 2 * p if ac[min(len(ac) - 1, 2 * p)] > 0.1 else p
    lo, hi = int(tahmin * 0.8), min(len(ac) - 1, int(tahmin * 1.2) + 1)
    if hi <= lo + 1:
        return float(tahmin)
    t = lo + int(np.argmax(ac[lo:hi]))
    return tepe_incelt(ac, t)


# ---------------------------------------------------------------- düzleştirme
def kenar_dogrulari(koyu):
    """Her satırdaki en geniş koyu bölgenin sol/sağ kenarına doğru oturtur."""
    h, w = koyu.shape
    ys, L, R = [], [], []
    for y in range(0, h, 4):
        satir = koyu[y]
        if satir.sum() < 0.2 * w:
            continue
        d = np.diff(np.r_[0, satir.astype(np.int8), 0])
        bas, son = np.where(d == 1)[0], np.where(d == -1)[0]
        i = int(np.argmax(son - bas))
        ys.append(y); L.append(bas[i]); R.append(son[i])
    if len(ys) < 5:
        return None
    ys, L, R = map(np.array, (ys, L, R))
    genis = R - L
    iyi = genis > 0.6 * np.median(genis)

    def oturt(v):
        m = iyi.copy()
        for _ in range(3):
            k = np.polyfit(ys[m], v[m], 1)
            hata = np.abs(np.polyval(k, ys) - v)
            m = iyi & (hata < max(6, 2.5 * np.median(hata[m])))
        return k

    return oturt(L), oturt(R)


def seridi_ac(gri, roi):
    x, y, w, h = roi
    G = cv2.GaussianBlur(gri[y:y + h, x:x + w], (9, 9), 0)
    t, _ = cv2.threshold(G, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    koyu = cv2.morphologyEx((G < t).astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    # Yan yana sütunlar arasındaki ince açık boşlukları birleştir
    koyu = cv2.morphologyEx(koyu, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1)))
    kd = kenar_dogrulari(koyu)
    if kd is None:
        return None
    kL, kR = kd
    yy = np.arange(h, dtype=np.float32)
    Lx, Rx = np.polyval(kL, yy), np.polyval(kR, yy)
    Wn = int(np.median(Rx - Lx))
    u = np.linspace(0, 1, Wn, dtype=np.float32)
    mapx = (Lx[:, None] + (Rx - Lx)[:, None] * u[None, :] + x).astype(np.float32)
    mapy = np.repeat((yy + y)[:, None], Wn, axis=1).astype(np.float32)
    serit = cv2.remap(gri, mapx, mapy, cv2.INTER_LINEAR)
    koyu_s = cv2.remap(koyu * 255, mapx - x, mapy - y, cv2.INTER_NEAREST) > 0
    return serit, koyu_s, mapx, mapy


# ---------------------------------------------------------------- sayım
def sutun_say(pin, P0):
    """Düzleştirilmiş tek alt sütunda (n, sınır_y_listesi) döndürür."""
    h, w = pin.shape
    orta = slice(int(w * 0.15), int(w * 0.85))
    prof = pin[:, orta].mean(1)
    # Pin sıraları: bir konnektörün iki sırası adımın ~1/4 ve ~3/4'ündedir.
    ince = gaussian_filter1d(prof, max(1.0, P0 / 12))
    tep, _ = find_peaks(ince, distance=max(2, int(P0 * 0.3)))
    if len(tep) < 2:
        return 0, []
    esik = 0.4 * np.median(np.sort(ince[tep])[-max(2, len(tep) // 2):])
    tep = tep[ince[tep] > esik]
    # Sıra zincirleri: parlama vb. yüzünden birkaç sıra kaçsa da zincir kopmaz;
    # yalnızca gerçek boşlukta (>= 2.5 konnektör) ayrı yığın sayılır.
    zincir, bas = [], 0
    for i in range(1, len(tep) + 1):
        if i == len(tep) or tep[i] - tep[i - 1] > 2.5 * P0:
            zincir.append(tep[bas:i]); bas = i
    en_uzun = max(len(z) for z in zincir)
    zincir = [z for z in zincir if len(z) == en_uzun or len(z) >= 4]
    sonuc_n, sinirlar = 0, []
    for z in zincir:
        # Uçta tek başına kalan tepe (tepsi kenarı yansıması vb.) pin sırası değildir:
        # gerçek sıralar komşusuna en fazla ~yarım adım uzaktadır.
        while len(z) > 2 and z[1] - z[0] > 0.75 * P0:
            z = z[1:]
        while len(z) > 2 and z[-1] - z[-2] > 0.75 * P0:
            z = z[:-1]
        # gövde üst yüzü / gölge sayılmasın: uçlar ilk ve son pin sırasından
        y0 = max(0, int(z[0] - P0 / 4))
        y1 = min(h, int(z[-1] + P0 / 4))
        n, s = _araligi_say(prof, y0, y1, P0)
        sonuc_n += n
        sinirlar.extend(s)
    return sonuc_n, sinirlar


def _araligi_say(prof, y0, y1, P0):
    if y1 - y0 < 0.5 * P0:
        return 0, []
    # Yerel adım: kayan pencerelerle (perspektif yüzünden adım boyunca değişir)
    pencere = int(8 * P0)
    adimlar, merkez = [], []
    for c in range(y0, y1, max(1, int(2 * P0))):
        a, b = max(y0, c - pencere // 2), min(y1, c + pencere // 2)
        if b - a >= 3 * P0:
            P = konnektor_adimi(prof[a:b], P0)
            if P and 0.75 * P0 < P < 1.25 * P0:
                adimlar.append(P); merkez.append((a + b) / 2)
    if adimlar:
        Py = np.interp(np.arange(y0, y1), merkez, adimlar)
    else:
        Py = np.full(y1 - y0, P0)
    kumulatif = np.cumsum(1.0 / Py)          # her piksel kaç konnektör ediyor
    n = int(round(kumulatif[-1]))
    # Görsel için sınırlar: kümülatifi n'e ölçekleyip tam sayı geçişleri
    k = kumulatif * (n / kumulatif[-1]) if n else kumulatif
    sinir = [y0] + [y0 + int(np.searchsorted(k, i)) for i in range(1, n)] + [y1]
    return n, (list(zip(sinir[:-1], sinir[1:])) if n else [])


def bolge_say(gri, roi):
    r = seridi_ac(gri, roi)
    if r is None:
        return None
    serit, koyu, mapx, mapy = r
    pin = pin_haritasi(serit)
    P0 = konnektor_adimi(pin[koyu.mean(1) > 0.5].mean(1)
                         if (koyu.mean(1) > 0.5).sum() > 20 else pin.mean(1))
    if P0 is None:
        return None
    Wn = serit.shape[1]
    k = max(1, int(round(Wn / (GENISLIK_ORANI * P0))))
    # Alt sütun sınırlarını, beklenen yerin çevresindeki doku vadisine oturt
    kol = gaussian_filter1d(pin.mean(0), 3)
    sinirlar = [0]
    for i in range(1, k):
        hedef = i * Wn / k
        lo, hi = int(hedef - 0.15 * Wn / k), int(hedef + 0.15 * Wn / k)
        sinirlar.append(lo + int(np.argmin(kol[lo:hi])) if hi > lo else int(hedef))
    sinirlar.append(Wn)
    sutunlar = []
    for c0, c1 in zip(sinirlar[:-1], sinirlar[1:]):
        n, ys = sutun_say(pin[:, c0:c1], P0)
        sutunlar.append(dict(c0=c0, c1=c1, adet=n, sinir=ys))
    return P0, sutunlar, mapx, mapy


def roi_sec(img):
    olcek = min(1.0, 1400 / max(img.shape[:2]))
    kucuk = cv2.resize(img, None, fx=olcek, fy=olcek)
    print("Konnektör bloklarını kutuya alın: her kutudan sonra ENTER/SPACE, bitince ESC.")
    kutular = cv2.selectROIs("Konnektor bloklarini sec", kucuk, showCrosshair=False)
    cv2.destroyAllWindows()
    return [tuple(int(round(v / olcek)) for v in k) for k in kutular]


def main():
    ap = argparse.ArgumentParser(description="2x5 header konnektörlerini fotoğraftan sayar.")
    ap.add_argument("resim")
    ap.add_argument("--roi", action="append", default=[],
                    help="x,y,w,h (orijinal piksel). Birden çok kez verilebilir.")
    ap.add_argument("--cikti", help="Kontrol görseli yolu (varsayılan: <resim>_sayim.jpg)")
    a = ap.parse_args()

    img = resim_oku(a.resim)
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rois = [tuple(int(v) for v in r.split(",")) for r in a.roi] or roi_sec(img)
    if not rois:
        sys.exit("Hiç bölge seçilmedi.")
    asil_rois = list(rois)

    # Yığınlar yatay uzanıyorsa (kutuların çoğu enine) resmi 90° döndür:
    # sayım dikey yığın varsayar, sonuç görseli sonda geri döndürülür.
    yatay = sum(w > h for (_, _, w, h) in rois) > len(rois) / 2
    if yatay:
        H = img.shape[0]
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        gri = cv2.rotate(gri, cv2.ROTATE_90_CLOCKWISE)
        rois = [(H - y - h, x, h, w) for (x, y, w, h) in rois]

    vis = img.copy()
    toplam = 0
    for i, roi in enumerate(rois, 1):
        x, y, w, h = roi
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 120, 0), 4)
        r = bolge_say(gri, roi)
        if r is None:
            print(f"Bölge {i}: konnektör deseni bulunamadı (en az 3-4 konnektörlük yığın gerekir)")
            continue
        P0, sutunlar, mapx, mapy = r
        bolge_top = sum(s["adet"] for s in sutunlar)
        toplam += bolge_top
        detay = " + ".join(str(s["adet"]) for s in sutunlar)
        print(f"Bölge {i} {asil_rois[i - 1]}: {bolge_top} adet  (sütunlar: {detay}; "
              f"konnektör adımı ≈ {P0:.0f}px)")

        def nokta(yr, ur):  # düz şerit koordinatı -> orijinal resim
            yr = int(np.clip(yr, 0, mapx.shape[0] - 1)); ur = int(np.clip(ur, 0, mapx.shape[1] - 1))
            return int(mapx[yr, ur]), int(mapy[yr, ur])

        for s in sutunlar:
            for j, (ya, yb) in enumerate(s["sinir"]):  # her konnektör: (üst, alt)
                for yy in (ya, yb):
                    cv2.line(vis, nokta(yy, s["c0"] + 2), nokta(yy, s["c1"] - 3), (0, 255, 0), 2)
                cx, cy = nokta((ya + yb) / 2, (s["c0"] + s["c1"]) / 2)
                cv2.circle(vis, (cx, cy), 7, (0, 0, 255), -1)
                cv2.putText(vis, str(j + 1), (cx + 10, cy + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(vis, str(bolge_top), (x, max(40, y - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 120, 0), 6)

    print(f"\nTOPLAM: {toplam} konnektör")
    cikti = a.cikti or os.path.splitext(a.resim)[0] + "_sayim.jpg"
    if yatay:
        vis = cv2.rotate(vis, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(cikti, vis)
    print(f"Kontrol görseli: {cikti}")


if __name__ == "__main__":
    main()
