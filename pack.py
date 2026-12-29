"""Pack trained Gujarati weights into a single zero-import Python file: smol_gujju_tts.py."""

import argparse
import ast
from pathlib import Path

import numpy as np

from g2p import P

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
ALPHABET = "".join(chr(i) for i in range(33, 127) if i not in (34, 92))
TOTAL = 4096
NP = len(P)
SHAPES = ((5 * NP + 5, 44), (40, 44), (41, 40), (3 * NP + 18, 18))


def encode_rans(weights):
    if tuple(w.shape for w in weights) != SHAPES:
        raise ValueError(f"unexpected shapes: {[w.shape for w in weights]} vs {SHAPES}")
    values = np.concatenate([w.ravel() for w in weights])
    if not np.issubdtype(values.dtype, np.integer) or np.abs(values.astype(int)).max() > 31:
        raise ValueError("expected integer weights in [-31, 31]")
    symbols = values.astype(int) + 31
    counts = np.bincount(symbols, minlength=63)
    target = 1 + counts * (TOTAL - len(counts)) / counts.sum()
    freq = target.astype(int)
    freq[np.argsort(freq - target)[: TOTAL - freq.sum()]] += 1
    start = freq.cumsum() - freq
    state = 1 << 24
    digits = []

    def emit(x):
        x, digit = divmod(x, len(ALPHABET))
        digits.append(ALPHABET[digit])
        return x

    for symbol in reversed(symbols):
        width = int(freq[symbol])
        while state >= TOTAL * len(ALPHABET) * width:
            state = emit(state)
        block, offset = divmod(state, width)
        state = block * TOTAL + offset + int(start[symbol])
    while state:
        state = emit(state)
    data = "".join(reversed(digits))
    chunks = [f' b"{data[i : i + 120]}"' for i in range(0, len(data), 120)]
    return "A,U,O,H = unpack(\n" + "\n".join(chunks) + ",\n " + str(freq.tolist()) + ")"


TEMPLATE = '''# smol-gujju-tts: Offline Gujarati text to speech in one Python file. Zero imports.
# Trained on SPRINGLab/IndicTTS_Gujarati using the small-tts parametric vocoder recipe.
P = " @AiueEoOYWkKgGcCjJTXDQNtFZdnpfbBmyrlLvSsh"
V = "@AiueEoOYW"
NP = 42

IV = {"\\u0a85":"@","\\u0a86":"A","\\u0a87":"i","\\u0a88":"i","\\u0a89":"u","\\u0a8a":"u","\\u0a8b":"ru","\\u0a8d":"E","\\u0a8f":"e","\\u0a90":"Y","\\u0a91":"O","\\u0a93":"o","\\u0a94":"W"}
MT = {"\\u0abe":"A","\\u0abf":"i","\\u0ac0":"i","\\u0ac1":"u","\\u0ac2":"u","\\u0ac3":"ru","\\u0ac4":"ru","\\u0ac5":"E","\\u0ac7":"e","\\u0ac8":"Y","\\u0ac9":"O","\\u0acb":"o","\\u0acc":"W"}
CN = dict(zip("કખગઘઙચછજઝઞટઠડઢણતથદધનપફબભમયરલળવશષસહ","kKgGncCjJnTXDQNtFdZnpfbBmyrlLvSSsh"))
DG = {"0":"Suny@","1":"ek","2":"be","3":"tr@N","4":"cAr","5":"pAnc","6":"C@","7":"sAt","8":"AX","9":"n@v"}
for _i,_k in enumerate("૦૧૨૩૪૫૬૭૮૯"): DG[_k] = DG[str(_i)]
RM = {"ngh":"nG","chh":"C","kh":"K","gh":"G","ch":"c","jh":"J","th":"F","dh":"Z","ph":"f","bh":"B","sh":"S","aa":"A","ee":"i","ii":"i","oo":"u","uu":"u","ai":"Y","au":"W","ng":"n","ny":"n","a":"@","e":"e","i":"i","o":"o","u":"u","k":"k","g":"g","c":"c","j":"j","t":"t","d":"d","n":"n","p":"p","f":"f","b":"b","m":"m","y":"y","r":"r","l":"l","v":"v","w":"v","s":"s","h":"h","z":"j","q":"k","x":"ks"}
RW = {"cho":"Co","chho":"Co","che":"Ce","chhe":"Ce","chu":"Cu","chhu":"Cu","bhai":"BAi","mota":"moTA","kyare":"kyAre","bau":"b@hu","bauj":"b@huj","pohchisu":"p@honciSu"}
WK = set("ne mA Fi no ni nu nA ke to p@N Ce h@tu h@tA h@ti @ne e @ j j@".split())

def g2p_gu(w):
  toks,i,n = [],0,len(w)
  while i<n:
    ch = w[i]
    if ch=="\\u0a9c" and i+2<n and w[i+1]=="\\u0acd" and w[i+2]=="\\u0a9e":
      toks += [["C","g",1],["C","n",0]]
      i += 3
      if i<n and w[i]=="\\u0acd": toks[-1][2]=1; i+=1
      elif i<n and w[i] in MT:
        for s in MT[w[i]]: toks.append(["V" if s in V else "C",s,1])
        i += 1
      else: toks.append(["V","@",0])
      continue
    if ch in CN:
      c = CN[ch]; i += 1
      if i<n and w[i]=="\\u0abc": i += 1
      if i<n and w[i]=="\\u0acd": toks.append(["C",c,1]); i += 1
      elif i<n and w[i] in MT:
        toks.append(["C",c,0])
        for s in MT[w[i]]: toks.append(["V" if s in V else "C",s,1])
        i += 1
      else: toks += [["C",c,0],["V","@",0]]
    elif ch in IV:
      for s in IV[ch]: toks.append(["V" if s in V else "C",s,1])
      i += 1
    elif ch in "\\u0a81\\u0a82": toks.append(["N","n",1]); i += 1
    elif ch=="\\u0a83": toks.append(["C","h",1]); i += 1
    else: i += 1
  if not toks: return ""
  res = []
  for idx,t in enumerate(toks):
    if t[0]=="N":
      nxt = next((toks[k][1] for k in range(idx+1,len(toks)) if toks[k][0]=="C"),None)
      if nxt: res.append(["C","m" if nxt in "pfbBm" else "N" if nxt in "TXDQN" else "n",1])
    else: res.append(t)
  toks = res
  if not toks: return ""
  vi = [idx for idx,t in enumerate(toks) if t[0]=="V"]
  keep = [1]*len(toks)
  if len(vi)>=2 and toks[-1][0]=="V" and toks[-1][1]=="@" and not toks[-1][2]:
    if not (len(toks)>=3 and toks[-2][0]=="C" and toks[-3][0]=="C" and toks[-3][2]): keep[-1]=0
  for idx in range(len(toks)-3,1,-1):
    if keep[idx] and toks[idx][0]=="V" and toks[idx][1]=="@" and not toks[idx][2]:
      if toks[idx-1][0]=="C" and not toks[idx-1][2] and toks[idx-2][0]=="V" and keep[idx-2] and toks[idx+1][0]=="C" and not toks[idx+1][2] and toks[idx+2][0]=="V" and keep[idx+2] and toks[idx-1][1]!="h":
        keep[idx] = 0
  return "".join(t[1] for t,k in zip(toks,keep) if k and t[1] in P[1:])

def read(w):
  if w in DG: return DG[w]
  if any("\\u0a80"<=c<="\\u0aff" for c in w): return g2p_gu(w)
  w = w.lower()
  if w in RW: return RW[w]
  out,i = "",0
  while i<len(w):
    if w[i:]=="ai": out += "Ai"; break
    if i==len(w)-1 and w[i]=="a" and len(w)>1: out += "A"; break
    k = next((m for m in (3,2,1) if w[i:i+m] in RM),0)
    if k: out += RM[w[i:i+k]]; i += k
    else: i += 1
  return out

def phrases(text):
  ws,w = [],""
  for c in text.strip()+".":
    if ("\\u0a80"<=c<="\\u0aff" and not ("\\u0ae6"<=c<="\\u0aef")) or ("a"<=c.lower()<="z"): w += c
    else:
      if w: ws.append(w); w = ""
      if c in DG: ws.append(c)
      if ws and (c in ".,!?;:\\n\\u0964\\u0965" or len(ws)>26):
        yield ws,("?" if c=="?" else "," if c in ",;:" else ".")
        ws = []

def phones(ws):
  res = []
  for j,w in enumerate(ws):
    p = read(w)
    if not p: continue
    vs = [i for i,c in enumerate(p) if c in V]
    k = next((i for i in vs if p[i]!="@"),vs[0] if vs else 0)
    weak = p in WK
    for i,c in enumerate(p):
      stress = abs(k-i)<=2 and p[k]!="@" and all(abs(x-i)+.3*(x<i)>=abs(k-i)+.3*(k<i) for x in vs[:4])
      res.append((P.index(c),(i==0)-.5,(i+1==len(p))-.5,stress-.5,j==len(ws)-1,weak,i==k,j))
  return res

def unpack(data,freq):
  lut = []
  for i,n in enumerate(freq): lut.extend([(i-31,n,len(lut))]*n)
  state,stream = 0,iter(data)
  def row(size):
    nonlocal state
    out = []
    for _ in range(size):
      while state < 1<<24:
        c = next(stream)
        state = state*92 + c-33-(c>34)-(c>92)
      block,offset = divmod(state,4096)
      value,n,start = lut[offset]
      state = block*n+offset-start
      out.append(value)
    return out
  return [[row(n) for _ in range(m)] for m,n in ((215,44),(40,44),(41,40),(144,18))]

__WEIGHTS__

BIAS = __BIAS__
SCALES = __SCALES__
MED_F0 = __MED_F0__
F0_SCALE = __F0_SCALE__
MED_DUR = __MED_DUR__

def dot(x,y): return sum(a*b for a,b in zip(x,y))
def tanh(x): return 2/(1+2.718281828**(-2*x))-1

def plan(ws,punc):
  ps = phones(ws)
  spans,pitch,beats = [],[],[]
  for i,(c,b,e,s,last,weak,peak,j) in enumerate(ps):
    l = ps[i-1][0] if i else 0
    d = len(ps)-1-i
    r = ps[i+1][0] if d else 0
    q = punc=="?"
    g = (b,e,s,last,weak,peak,j==0,i/len(ps)-.5,1/(1+i*.4),1/(1+d*.4),d<3,q,q/(1+d*.3),P[c] in V,1)
    h = [tanh((x+y+z+dot(g,t))/16) for x,y,z,*t in zip(H[c],H[NP+l],H[2*NP+r],*H[3*NP:-3])]
    logdur,a,u = [dot(h,k)/16 for k in H[-3:]]
    n = max(6,min(46,round(MED_DUR*2**(logdur/1.7)*(1-.08*weak))))
    spans.append((l,c,r,b,e,s,n,weak))
    if peak and not weak: beats.append((len(pitch)+n*.47,(1j**(j*1.38)).real))
    pitch.extend(a+(u-a)*((k+.5)/n-.26)*2 for k in range(n))
  size = len(pitch)
  for _ in range(3):
    x = pitch[:1]*6+pitch+pitch[-1:]*6
    pitch = [sum(x[j:j+13])/13 for j in range(size)]
  for j,y in beats:
    for k in range(max(0,int(j)-55),min(size,int(j)+56)):
      pitch[k] += (.10+.22*y)*2.71828**(-((k-j)/24)**2)
  return spans,pitch

def predict(l,c,r,b,e,s,d,t):
  rows = (A[c],A[NP+c],A[2*NP+c],A[3*NP+l],A[4*NP+r],*A[5*NP:])
  s0,s1,s2 = SCALES
  h = [tanh((x+y*t+w*t*t+u*(1-t)**2/4+v*(1+t)**2/4+.65*(b*a+e*f+s*g)+d*m+j)*s0)
       for x,y,w,u,v,a,f,g,m,j in zip(*rows)]
  h = [tanh(dot(row,h)*s1) for row in U]
  return [dot(row,h)*s2 for row in O]

def spectrum(c,t,s,out):
  v = 0 if c in "sSf" else min(1,max(0,out[0]/7+.5))
  x = [a+b for a,b in zip(out[1:],BIAS)]
  y = x[:1]*4+x+x[-1:]*4
  # Gentle formant sharpening to counter neural MSE smoothing
  x = [a+.20*(a-sum(y[i:i+9])/9) for i,a in enumerate(x)]
  if c in "sSf": x = [a+.18 for a in x]
  return v,x,(sum(4**a for a in x)**.5+.3)**(-.12)

def phrase(ws,punc):
  spans,pitch = plan(ws,punc)
  i = 0
  for l,c,r,b,e,s,n,weak in spans:
    g,j = n/MED_DUR,0
    while g<.7: g*=2; j-=1
    while g>1.4: g/=2; j+=1
    d = .46*(j+2.88539*(g-1)/(g+1))
    for k in range(n):
      t = (k+.5)/n
      left = len(pitch)-i
      f = MED_F0+pitch[i]*F0_SCALE+3.5*(1j**(i*.036)).imag
      f += max(0,1-left/65)**1.6*(36 if punc=="?" else 14 if punc=="," else -10)
      v,x,rms = spectrum(P[c],t,s,predict(l,c,r,b,e,s,d,t*2-1))
      rms *= .92+.12*(1j**(i*.029)).imag**2
      rms *= (1-.12*weak+.05*pitch[i]+.06*s)
      yield min(__F0_HI__,max(__F0_LO__,f)),v,x,rms*(1-.50*max(0,1-left/28)**2)
      i += 1

def frames(text):
  pause = (MED_F0,0,None,0)
  yield from [pause]*18
  found = False
  for ws,punc in phrases(text):
    found = True
    yield from phrase(ws,punc)
    yield from [pause]*(28 if punc=="," else 50)
  if not found: raise ValueError("expected Gujarati or Latin text")

rev = [int(f"{i:08b}"[::-1],2) for i in range(256)]
stages = [[1j**(i*2/n) for i in range(n)] for n in (1,2,4,8,16,32,64,128)]
window = [(1j**(i/128)).imag for i in range(256)]

def fft(x):
  y = [x[i] for i in rev]
  for roots in stages:
    n = len(roots)
    for j in range(0,256,2*n):
      for i,z in enumerate(roots,j):
        a,b = y[i],z*y[i+n]
        y[i],y[i+n] = a+b,a-b
  return y

def bands():
  edges = [*range(0,3201,100),3500,3800,4150,4600,5200,5900,6700,7600,8000]
  i = 0
  for j in range(129):
    f = 16000*j/256
    while edges[i+1]<f: i += 1
    a = (f-edges[i])/(edges[i+1]-edges[i])
    yield i,1-a,a,.998-min(.31,.30*(f/3500)**2)-.54*min(1,(f/4800)**2)

bins = list(bands())

def filter_frame(w,prev,x,nxt,v):
  x = [a*.28+b*.44+c*.28 for a,b,c in zip(prev or x,x,nxt or x)]
  x = [x[0]-2]+x+[x[-1]-1.6]
  g = [x[i]*l+x[i+1]*h for i,l,h,_ in bins]
  cep = fft(g+g[-2:0:-1])
  env = fft([cep[0]/256]+[m.real/128 for m in cep[1:128]]+[cep[128]/256]+[0]*127)
  sig = fft([a*b for a,b in zip(window,w)])
  band = [0]
  for i in range(1,129):
    a,b = sig[i],sig[-i].conjugate()
    q = bins[i][3]*v**.73
    band.append(((a+b)*q**.5-1j*(a-b)*(1-q)**.5)*2**env[i])
  return fft(band+[h.conjugate() for h in band[-2:0:-1]])

def speak(text):
  """Return signed 16-bit little-endian mono PCM at 16 kHz."""
  z,phase,step = 123,0,1
  w,y = [0j]*128,[0.]*256
  buf,out = [],bytearray()
  for f,v,x,r in frames(text):
    buf = (buf+[(f,v,x,r)])[-4:]
    for _ in range(80):
      z = z*48271%2147483647
      w.append((z/1073741824-1)*1.73205j)
      phase += f/16000
      if phase>=step:
        phase -= step
        step = 1+.008*(z/1073741824-1)
        t = phase*16000/f
        a = (16000/f)**.5*(.90+.20*z/2147483648)
        w[-1] += a*(1-t)
        w[-2] += a*t
    if len(buf)<3: continue
    _,v,x,r = buf[-3]
    if x:
      cur = filter_frame(w,buf[0][2],x,buf[-2][2],v)
      for i,a in enumerate(window): y[i] += a*cur[-i].real*r*80/256**2
    for a in y[:80]:
      a *= 1.74
      a = min(.995,max(-.995,a/(1+.18*a*a)))
      out.extend(int(a*31700).to_bytes(2,"little",signed=True))
    y = y[80:]+[0.]*80
    w = w[80:]
  return bytes(out)

def save(pcm):
  def u32(n): return n.to_bytes(4,"little")
  header = (b"RIFF"+u32(len(pcm)+36)+b"WAVEfmt "+u32(16)+b"\\x01\\0\\x01\\0"
            +u32(16000)+u32(32000)+b"\\x02\\0\\x10\\0data"+u32(len(pcm)))
  i = 0
  while True:
    name = "gujju_voice"+(str(i) if i else "")+".wav"
    try:
      with open(name,"xb") as f: f.write(header); f.write(pcm)
      return name
    except FileExistsError: i += 1

if __name__=="__main__":
  try:
    with open(0,"rb",closefd=False) as stdin:
      text = input("> ") if stdin.isatty() else stdin.read().decode()
    print(save(speak(text)))
  except (ValueError,EOFError) as error:
    raise SystemExit(str(error) or "expected Gujarati or Latin text")
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", choices=["female", "male"], default="female")
    args = parser.parse_args()

    build_dir = BUILD / "male" if args.voice == "male" else BUILD
    out_path = ROOT / ("smol_gujju_tts_male.py" if args.voice == "male" else "smol_gujju_tts.py")

    with np.load(build_dir / "weights.npz") as saved:
        weights = [saved[k] for k in "AUOH"]
        spec_bias = [round(float(x), 3) for x in saved["spec_bias"]]
        scales = [round(float(x), 5) for x in saved["scales"]]
        med_f0 = round(float(saved["med_f0"]), 1)
        std_f0 = round(float(saved["std_f0"]), 1)
        med_dur = round(float(saved["med_dur"]), 2)

    f0_lo = max(65, round(med_f0 - 65))
    f0_hi = min(360, round(med_f0 + 130))

    assignment = encode_rans(weights)
    code = (
        TEMPLATE.replace("__WEIGHTS__", assignment)
        .replace("__BIAS__", str(spec_bias))
        .replace("__SCALES__", str(scales))
        .replace("__MED_F0__", str(med_f0))
        .replace("__F0_SCALE__", str(std_f0))
        .replace("__MED_DUR__", str(med_dur))
        .replace("__F0_LO__", str(f0_lo))
        .replace("__F0_HI__", str(f0_hi))
    )
    if args.voice == "male":
        code = code.replace('name = "gujju_voice"', 'name = "gujju_male_voice"')

    # Verify zero imports via AST!
    tree = ast.parse(code)
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Import, ast.ImportFrom)), f"Found import: {node}"

    out_path.write_text(code, encoding="utf-8")

    # Verify lossless rANS round-trip!
    ns = {}
    exec(code, ns)
    for got, exp in zip((ns["A"], ns["U"], ns["O"], ns["H"]), weights):
        np.testing.assert_array_equal(np.array(got, dtype=np.int8), exp)

    size_b = out_path.stat().st_size
    print(f"Packed {out_path} ({size_b} bytes = {size_b/1024:.2f} KiB, F0={med_f0}Hz [{f0_lo}..{f0_hi}]) — zero imports & lossless rANS verified!")


if __name__ == "__main__":
    main()
