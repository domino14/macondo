# Board assets

- `studio_small_09_1k.hdr`: the Studio style's lighting environment, the
  studio its tiles and board reflect. "Studio Small 09" by Sergej
  Majboroda, from Poly Haven
  (https://polyhaven.com/a/studio_small_09), CC0. liwords' 3D board and
  macondo render use the same one.
- `roboto_mono_bold.typeface.json`: the Woogles style's tile letters, as
  woogles.io draws them. Roboto Mono Bold
  (https://github.com/googlefonts/RobotoMono), SIL Open Font License 1.1
  (`RobotoMono-OFL.txt`). Its overlapping contours removed (fontTools'
  removeOverlaps), then made a three.js typeface by three's TTFLoader,
  with its contours reversed: Basic Latin, Latin-1 and Latin Extended-A.
- `courier_prime_regular.typeface.json`: the Woogles style's coordinates,
  as woogles.io draws them. Courier Prime
  (https://github.com/quoteunquoteapps/CourierPrime), SIL Open Font
  License 1.1 (`CourierPrime-OFL.txt`). Made the same way (its contours
  as they are): the digits and capitals only.
