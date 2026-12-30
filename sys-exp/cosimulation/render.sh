source "$(dirname "$0")/env.sh"
for file in "$D"/figures/*.pdf;do /usr/bin/pdftoppm -singlefile -scale-to 540 -png "$file" "$T/$(basename "$file" .pdf)"; done
python - <<'PY'
from PIL import Image
from native import *
dest=Image.new('RGB',(1080,1220),'white')
for n,f in enumerate(sorted(T.glob('figure_*.png'))):
    dest.paste(Image.open(f),((n%2)*540,(n//2)*305))
dest.save(D/'figures/review.png')
PY
