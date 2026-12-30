source "$(dirname "$0")/env.sh"
python "$Y/check.py"
python "$Y/readiness.py"
python "$Y/plots.py"
for file in "$B"/figures/*.pdf;do /usr/bin/pdftoppm -singlefile -scale-to 500 -png "$file" "$T/$(basename "$file" .pdf)"; done
python - <<'PY'
from PIL import Image
from core import *
im=Image.new('RGB',(1000,6*285),'white')
for i,p in enumerate(sorted(T.glob('fig_*.png'))):im.paste(Image.open(p),((i%2)*500,(i//2)*285))
im.save(D/'figures/overview.png')
PY
if [[ ! -e "$B/after" ]];then bash "$Y/protect.sh" "$B" "$T" after;fi
diff -rq "$B/before" "$B/after"
bash "$Y/package.sh" "$B" "$T"
