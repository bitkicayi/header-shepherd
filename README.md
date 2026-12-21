# header-shepherd

i had photos of trays full of 2x5 smd female headers, and i needed to know how many were in each one. a full lane holds about 132 of them in two columns, packed so tight that counting by hand is how you end up at 63, or 64, or back at 1.

so i hired a shepherd. you draw a fence around each lane, it counts the flock inside, and it numbers every single head on a copy of the photo, so you check its work instead of taking its word for it.

![a plastic tray seen from above: five full lanes of black 2x5 headers and one short one. a blue box around each lane carries its count, 132 for the full ones and 40 for the short one; green lines separate every header and a red dot sits on each](docs/demo.jpg)

made this for myself. use it if you want ([mit](LICENSE)). it knows one breed of sheep. it knows it well.

## the flock it knows

- **2x5 smd female headers, photographed from above**, lined up side by side in the lanes of a tray. a lane can hold any number of columns; the shepherd splits it by width.
- **upright or sideways photos.** if most of your fences are wider than they are tall, it turns the photo 90° before counting and turns the result picture back.
- **perspective.** lanes that lean because the phone wasn't perfectly level are straightened first, and a header's size is measured again along the lane, since the far end of the photo is smaller than the near end.
- **iphone heic** as well as jpeg and png.

the flock it doesn't know:

- **a single header on its own.** there is no repeating pattern to measure, so it says `konnektör deseni bulunamadı` instead of guessing. it needs a stack of three or four at least.
- **other connectors.** the ratio between a header's width and its length along the stack (`GENISLIK_ORANI = 2.15` at the top of the script) was measured on this one. a different header will probably be split into the wrong number of columns.
- **finding the lanes by itself.** you draw the fences. i tried letting it find them; it also found the floor, a pair of legs and a cable.

## let it out to pasture (python 3.10)

```bash
git clone https://github.com/bitkicayi/header-shepherd.git
cd header-shepherd
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

opencv, numpy, scipy, pillow and pillow-heif. no install step, it's one script.

## the count

```bash
# draw a box around each lane in the window. enter after each box, esc when done
.venv/bin/python konnektor_say.py tray.HEIC

# or hand it the fences directly: x,y,width,height in pixels of the original photo
.venv/bin/python konnektor_say.py tray.HEIC --roi 983,880,530,6510 --roi 1572,2720,535,4670

# choose where the numbered picture goes (default: tray_sayim.jpg next to the photo)
.venv/bin/python konnektor_say.py tray.HEIC --roi 983,880,530,6510 --cikti checked.jpg
```

it prints each lane and each column inside it, then the total:

```
Bölge 1 (983, 880, 530, 6510): 132 adet  (sütunlar: 66 + 66; konnektör adımı ≈ 96px)
Bölge 2 (1572, 2720, 535, 4670): 93 adet  (sütunlar: 46 + 47; konnektör adımı ≈ 95px)

TOPLAM: 225 konnektör
```

it speaks turkish only. `adet` is pieces, `sütunlar` is columns, `konnektör adımı` is how many pixels one header takes up along the stack, `TOPLAM` is the number you came for.

the box-drawing window is opencv's `selectROIs`, which needs the regular `opencv-python` (not `-headless`). every count on this page was made with `--roi`.

## how it counts

1. **finds the bodies.** inside each fence, the black plastic is separated from the clear tray with an otsu threshold, and a straight line is fitted to the left and right edge of the stack. the leaning lane is then resampled into a straight strip.
2. **splits the columns.** the width of the strip divided by the width of one header says how many columns there are; each cut is moved to the spot with the fewest pins near where it should be.
3. **measures a header.** the gold pins make a pattern that repeats once per header. autocorrelation finds that period, in sliding windows along the strip, because perspective makes it change.
4. **counts.** the stack runs from its first pin row to its last. its length, divided by the local size of a header, is the count. the numbered picture marks where each header should be, so a count that's off by one shows up as lines drifting away from the real gaps.

![close-up of the numbered picture: the left ends of two lanes, two columns each. a green line sits in every gap between headers and each header has a red dot with its number, 1 to 15](docs/closeup.jpg)

## how sure it is

four photos of the same kind of tray:

| photo | lanes | count |
| --- | --- | --- |
| 1 | 2 full, 1 small pile in a corner | 272 |
| 2 | 4 full, 1 partly filled | 621 |
| 3 | 7 full, 1 partly filled | 1000 |
| 4 | 5 full, 1 short | 700 |

every full lane came out at 132, except one: the left lane of the first photo is 133, because one of its columns holds 67 and the last of them sits half under the lip of the tray. the small pile (7) and the short lane (40) were also counted one by one by eye, and agreed. the long lanes were not counted by hand: i checked that the lines in the numbered picture sit in the real gaps from one end of each lane to the other, and that drawing the fences tighter or looser and reading the photo as jpeg instead of heic gave the same numbers.

so: it has been right every time i checked, and i checked by looking. look at the picture before you sign anything.

## when the flock doesn't add up

**`konnektör deseni bulunamadı`.** there are too few headers in that fence to show a pattern, or the fence missed the stack.

**a number sits on empty tray at the end of a column.** the fence reaches past the stack into a shadow or the bright lip of the tray. draw it tighter at that end.

**the lines drift away from the gaps halfway along.** strong glare can wash out the pins. it handled the glare in my photos, but if yours is worse, take the photo again with the light from another angle.

## türkçe

tepside şeritler halinde dizili 2x5 smd dişi header'ları üstten çekilmiş fotoğraftan sayar. her şeridi bir kutuyla siz işaretlersiniz (pencerede fareyle ya da `--roi x,y,genişlik,yükseklik` ile); script eğik şeridi düzeltir, sütunlara böler, pin deseninden bir konnektörün boyunu ölçer ve yığın boyunu buna bölerek sayar. her konnektörü numaralandırdığı bir kontrol görseli kaydeder; sayıyı imzalamadan önce o görsele bakın. tek başına duran bir konnektörü ve başka tip konnektörleri saymaz.
