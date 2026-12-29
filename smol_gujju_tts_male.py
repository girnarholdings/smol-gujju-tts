# smol-gujju-tts: Offline Gujarati text to speech in one Python file. Zero imports.
# Trained on SPRINGLab/IndicTTS_Gujarati using the small-tts parametric vocoder recipe.
P = " @AiueEoOYWkKgGcCjJTXDQNtFZdnpfbBmyrlLvSsh"
V = "@AiueEoOYW"
NP = 42

IV = {"\u0a85":"@","\u0a86":"A","\u0a87":"i","\u0a88":"i","\u0a89":"u","\u0a8a":"u","\u0a8b":"ru","\u0a8d":"E","\u0a8f":"e","\u0a90":"Y","\u0a91":"O","\u0a93":"o","\u0a94":"W"}
MT = {"\u0abe":"A","\u0abf":"i","\u0ac0":"i","\u0ac1":"u","\u0ac2":"u","\u0ac3":"ru","\u0ac4":"ru","\u0ac5":"E","\u0ac7":"e","\u0ac8":"Y","\u0ac9":"O","\u0acb":"o","\u0acc":"W"}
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
    if ch=="\u0a9c" and i+2<n and w[i+1]=="\u0acd" and w[i+2]=="\u0a9e":
      toks += [["C","g",1],["C","n",0]]
      i += 3
      if i<n and w[i]=="\u0acd": toks[-1][2]=1; i+=1
      elif i<n and w[i] in MT:
        for s in MT[w[i]]: toks.append(["V" if s in V else "C",s,1])
        i += 1
      else: toks.append(["V","@",0])
      continue
    if ch in CN:
      c = CN[ch]; i += 1
      if i<n and w[i]=="\u0abc": i += 1
      if i<n and w[i]=="\u0acd": toks.append(["C",c,1]); i += 1
      elif i<n and w[i] in MT:
        toks.append(["C",c,0])
        for s in MT[w[i]]: toks.append(["V" if s in V else "C",s,1])
        i += 1
      else: toks += [["C",c,0],["V","@",0]]
    elif ch in IV:
      for s in IV[ch]: toks.append(["V" if s in V else "C",s,1])
      i += 1
    elif ch in "\u0a81\u0a82": toks.append(["N","n",1]); i += 1
    elif ch=="\u0a83": toks.append(["C","h",1]); i += 1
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
  if any("\u0a80"<=c<="\u0aff" for c in w): return g2p_gu(w)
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
    if ("\u0a80"<=c<="\u0aff" and not ("\u0ae6"<=c<="\u0aef")) or ("a"<=c.lower()<="z"): w += c
    else:
      if w: ws.append(w); w = ""
      if c in DG: ws.append(c)
      if ws and (c in ".,!?;:\n\u0964\u0965" or len(ws)>26):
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

A,U,O,H = unpack(
 b"#2c6xEmD;P%X3#;MawfQa}}R-(tW}pmcZ94~1-&}w@[&ku_h%}5>4tu2isnoDYvoUC<Dl@X#E8^D`Wm+*R}FC1cS:I$QJ&s#OF+ptq{Es)k&]_Lw;$74fp2<"
 b"IJ=r#G5;E4!y'3Bh{ltM%$vT)P]I`SN?R+kUM9f!XP{)F*gjjlrl[::##k9F+hMPHm~iMeY3!n}VxL[(u;5(gR^A$JFQar=*!rV{%!k+H_u2}~>)J`VYSmf*"
 b"dw:0QC.JWYkjx9rPC-#CS6hACYlQ>1s9<i!R<Xu*i,.$iRk@|;Lh_#{Pm{j*/*XUj?okcnv:Ymf)$tEKNd^0RFE-g51B3?RjmT7Q!N?;ZR9dp[B;.OX0-Ty,"
 b"~PDKpTq4Q1Ma7oorTIBtj)2gM88T{19%=N]I'.f'QC=*eu!z7M.Su{F|P>[hTPPahuOVO^t355E-aBFD>W1`e#iHY?fk[HcB%r(K1,q^%Bq&XDe7&(0cy!'`"
 b"L_m>zPI.fLS9T2px{zq$h(*Dst5`7vVWj~_59!VwPI.<Y.$|g}b>u9|o`<;RTR_+@+;f)^<[[D?EwS?&Bp.!lV6S6vu8@F[f2RKJsx]sE0[g25j$+J(L];x:"
 b"!K&GD=F~dBa}EYk)@^LZpT_J]]*Ya#M&/W@>kOK|JM%CSM`m9+[^~vE)mAcpHFK#k%vH'}nkc{?<|VQ..Q=-5boJgE>l*j[q1hPK?Y9i|/5OCF]Ti4P~O*U9"
 b"viImxR3/#kvN0X&1h!YOyAuhrZ>&m`|H]GD|&zjf]QJ?rB/R7camPNZylUP`lRpd}6WD152,/VUpfLr^)yX;B]Bgmd#>WA/)@#%:n1C95xy/Fn?0hk<tZ<`#"
 b"4pw8i`VXVS;31fG&I9GrPjbf!($l&<9C3Fv,yvYj+g9js+4a4XD,i+rDsh=b5hKD7e?Owb1e2&en/B|H&0I!@^i=#%hNWP5odDvwdf~XvpR2l[bM%7a6#BR-"
 b"B0R>}}k%TF%U8Mta?uUr43*irx@UONXsWW,8$8?F,$Ss6jAu0PSrjq(0O1y[e#`.R>,oc$*p1j#sZM|)Bzie3^eYFMxXg~Be?FQ!yJ}-^jXb%e%*V&idxKO6"
 b"}z<A.tQ:1:bULpI/OdGfx+FA<=dw3+=G^}*K>*2]hjQR#cWLAI;'qCz)y;}pZ]|j^pvC,gh2'{R'j]49<k2`!):stKQ'gm^cDxv@/1XHZIr!BbcBppXhBSj7"
 b"]ZU7pY8:B@bXD@v^T0)WUfe2XZ>{n3(:%Q{uqmNEs{R]OFJU%OGqKF-Cl}5@3~(G//QqN*=]%?WSW'a5Co]cs7.oY@Mp#E[8rT[VQjW%#bnC;Zi'q`TGcHU<"
 b"x/0`;6H~V(^r8imQLP.I.[3)f;n!,$WX4N-#,;<aW'W@kSw&IgH4B30c87(/d;BPC4KdG@b/.Dy[5{=r,{fAOhS|z5PSvR^cD>N-~VF#=65)?wL>HL+f/Bd2"
 b"2}&reSN4F]b?mL9yoKYf9R1kR[_Tk1HoJ6Omt#/0Vp1o],)W;_4!yuIxCzq=zx)PL6$k#1Hq~!J/>T-sb*I#E},Y*8P.VFEgV^qFJ}ve0=:Lb|)NO.H<!!{d"
 b"!6S!{8J{YWTQ7t9P.NDSIaPUf<WxLQ[9CeqQI2XGOluz*8p$2)5p~CQXFxZ^{4<B@Y-VNoCDEGv&(+y:<H[cy?Rx$Z.weHI0Zh|2`4fEpA.kP)H|I8aINwAG"
 b"c]V3Z2`6j(|^Q*ZZmX*%3kp9G~+'=DOwd=6IR%=%>83|kw1wYc_?c6o24_F3pQn])[O]JL+@aA,=I@1v_~B0M}%7,VQ]w2?a`P{['#E(k_)@/bp`&l9;lRO<"
 b"*aC70[mFI*3te5;6=#MPBh)C:W!v+bumFu)C@KI8]}xD>iBUMpbWs8r{x@Wc-}Sfwg{'{QfO$gB$9WD^?ay>7)RpbmN]r*;a4c<L.S|Ob6Cpi/_SUGLPK=vj"
 b"4q1R`<hUcH=qWUPg*g{W(ynDA8?H:Qbyy)J=`.VxbkKqu0%nrT,SV7!'Ah}c.&Pf@9c@r`n<,}RF9J_}7IQCD=7I;HAHr-Cm|v|%^BHR#Ya#l^?NEamHyY3N"
 b"7yJmR}ibPG^_U5W.`iXXbM]c<iKzZc-V4h[LZcwUyam*=9$e=yz/exiqyr)&?~i{voodOIN*`T=JG`OkztzF}]deeWG3QVvO!YE7eJ_U!lvFd~R1]!WL!)U$"
 b"Q&-HU8%mG%6g2(;&!8sY/uuM#nV;BEH1k.6Ga5USI&_Q]Z3IDay+#vSi]QXq@,B_1VZD~Kt'`Oox/`T*+3nD?K2;bEN!8'g6L6?W@U?$_;%$Jl,Yz]@w'RlI"
 b"P3wF61uL$FAF|jB)x|Os5>hCO*K@%y+[>#oRd8%udM6PIqh<Yd5fpyN8Ha^E^KxEQ@)A|*Oan6/oJ#lJ54_]{8;w/e?~'o:;F7r|/Fyj!:YIqgR_Fz+DH):u"
 b"h$[z7.+YTnRDova_GP:opiJpZ~bjI6m</@Zy%vJC=$!8N`jV58{x)WR'X.eoniUEqdMNfw$gZrtdp@ANN`j%b*dK3y<o3[su`KYY$RNZtO:bSfL;!z?&ZNug"
 b"QO~z4.wyFzx*#@vj];7_]cG##>6%(zcI@+Bt0S3!a$HO^-ML{l5pdbo4~,?KN8tGGNzf#$rFIQ(W+8?@:>4aHT`A$?lm}I[07='(NT![af~Pn/W(M9;__J6F"
 b"`ifM|-djp}HrCF-oy=M!qP.dtA)UQN&$Vc@-}mJYt,`?8WQA{=o){oe^Yn?t9E:1E@8D=7HVLv[U-C;haQlN}'^x=.+CBE/sGa8$zOX&(fta~8w00]o<qP7B"
 b"j6-*`%!QNsMRA5[XL;$A5=y$a6/8f[{CYKTlFX0BDkito>%VDYA,Pk-h@pz%./I&QO~q]p6[f{E(c`Z5`t:f$qIp*wuU[[=fL{lJaFt6vJyI.8@JrPZ'0o4Q"
 b"k$]i'^)%xSrrie{:B{d%KFvs5Lu;k(!azTSeMx4an{95zzZvs9qPK`=tb;(rF1(~*U3~je8<O+-UG{j.x||Z7jZ<3k_3x+S]IywgH'TqjwcE'i|ke7$X{i|-"
 b"[0qjaH$W6jI3bdbzc5#l3mXj[8JeZ]Q8Gg0wE!.9'IoesmXytI5Q,rlg^SE_^I9a-'%%-&/jhqAPpqrX>pS5X7xsO2T`0c.._hH(P2!@}hhoSi1hU^=GO38b"
 b">@tuu.o{pV-a=S3*i|RYa1jxZ-G7lY7l`#GF}UfZX){{{M8z[a.Qj&s]ZKq%P5|J~A]$zY4>XgBa>?28IDU,3F~M;Kbwy6^B;H#a;zlK{z+M%n>Jxnuu7ky*"
 b"#dt}'g:JAeJ|-}}M>oI49l97SSxvUQ/:*LROYV@B^wqbkJN%Bu)$F&y=lrXX^AuuuOIWRA>I)X-Mf3/HUe3j/;Ta=&|q}TFj65TzkO>|c@^;1xik`>*;5=|Y"
 b")*9QPdIXl{=2&O_*fwLn7F,4y?_>`h5~nz32uPCQf~+}2@'v::%aD&hJeX@t0w-mFd[L+*&^a'nt~/N|2#:~%%L=-hgp/;4H$%591_1[T_28{*Knb*(R#U2H"
 b"E)jT8W]-AlSoudw1doTbr]gdo42IiX(_l3u$+h4{NAzm}6`EKbI}oO`>P0~<<D~9(DQiTn.j;!oSBp)H/=sk]j7rf.+QaD[zxQW0h?B*pm]V']jgO[}ZDUbD"
 b"C@Wo8n_TmO!nP)uEf`jS!3I.1c$00eg^@HPPD-*w,4N#P{Ni8UcWE`v~~q10D4W1D,uH9BBx*$<-eo<;-&/<JCu&ZWLu-p2>L4o5X=a0/dSv41e&t0T.-Gj*"
 b"/KPBF~&d2);<OXU>qJX,T0OMX!Dg[d)-O/6cF6T(;@LJoB7/I3^+9=v4}-ksP)7;3P!v/7XqN~nbQr~6R:iQ_!2Sg(AC9&xSEr%t@W%s/j0I=1!9}TZx;[EL"
 b"A'Z2h-OK2#sM.M5)!S^ysnbycKBYJX0~V+UAt`jwOX`RK)iYN(1IC*`(-9TP`oyRfe|6w'/FN;mZiqhSK!mWv|1nFHUL3^PvMT#uoj21*]m;%Ti+&(*A!Vts"
 b"1}Y=Xi#T.`o,#P+0b6(a=%s?Ge-Kg&zs-.741guUrmde,f8gO%+OP~kFDm*B>JSG?kMB9)!.u#k,[PPj,$Q_}EIEvi?!):MaAzbTj$WY}6w1t6^):afWA'BU"
 b"uMXD#kzF]VDS?_0iN)hFNtxLT~Ow5xSs&hbYFE1*YU%cQ_Nh4yFE`Cg9I>'BZ.wI7YKwGX$`IM@`[fI48Oc6$RQ2Hbn,R)v5px9Y'2^~M1L^L-.tj_qWM<)n"
 b"{;ZiO%tGH*1Cu;.Ta%E_:gBfjv#BR[Z>+z<23+z;sx/y3,qF^7D9P9a|qIe#{71,')R(3s$R5E?$2)Ok%/st`^ffslz:Ea$-aNT<vaZzc#%!>XnRVEGaBS.="
 b"}4Z{wl;`v?G)/KKbxg.k7z8S$-Q</Gl8q{97<!=S~V9`H/%'xiwC6WK%u,?jDG_a4>Y:2B+F[I#M7C*NW!BOA*0L%dApbS;#e!pBT{&VA_3?vO:O/v8i>]e7"
 b"PoV.TzW6R8wJB<mtb$K~]4IMEAYSS9p~t.[2|D!Fw)0.~)@a+KlOZtNM48'E3H,|I6QhvGxlH7L'c5(FmX-0o&W$NmUeI<:uW'$}U(RRfq:67J.{W@Yq'ROR"
 b"&,,G/N|j~Y$0K_IYHz^aXryDce/HzGY5.%d/]/A#sDW*pQJZA~IPD:7][!]VkNLh!Pe-Y0ITfTa&p/so7+]iyW'ZPHu4YhWI[XEIz(5wd{NYGQ1(!mc~vgxG"
 b"z~9^2LZ(c9{7ay#k*9o|T?Y*VcOMszD'4hke?.jW(fVX!1mbf,ZO!,62tK_hzu*-rPxf#re4`_<C?y<L-+#LM)W:vs[O-lw6=6Sj26HclHXHt2>1AZH6J(G0"
 b"xYpfl!SD!6}WSu&c672+X<58=?r`TSK6*20H)^7vCCFXL'eR0fV|a&4:}%{H?NeH(#^a>VRgb{l5aj5n[3SCa/H|f/sZGiuzLnF>9PON+p:,4a6}+`>oPH)7"
 b"R?q/evyA:1Qw71;ZT:GzIU&T3a,VNC0JzKv>st~8zc2=]ud5]Ko?yEPF;n]pHB:yE1;9F*L'~X<KEPx0W3guJP`vNr$D8{cpLgN=ATq-3rs{@gb2nRt|m7R,"
 b"F`TS>'Nhu'_LBC=[pn1z,gS|76BH@/aNm~7O;5lR>}~zv!^P;_Zub.JyO2qVVoukW.2f00kFM(Uc-Lg8-2$4+Sb+K-hSj?LKZ9;LD}c2xod95N+sY]6jR[a~"
 b"+j`8gd2+;!(6:NO0`%IEazsje{I'V#Q0*_omrUS|Jo.ZG4Y.vq2m3#w.8ol#J5['&ws.g`9|G&h|)h=]^nrhKsH](-;Ht6l>s4UoQ:$cb5MCNwi-O@UN?-&6"
 b"BWd%Whh4lfqI/wr;gF=0r0An,ubv6GNeGyNQuE:Xz'BA>Oh/h_]P?+a#V&.,6jVzcoLuWoh1_@dx54^tP>(x^I@&`Nf5=2I-fq<,=?9jfvQQf`a(mr?ExPgp"
 b"OOekSmE`W%EW.>S/gKqs-9$c}II$#{Nr^.&A,!:-YS#=NFMOdy-17zy?&i~0]R,QT3Q|Kc6LHMBH'GMSsD3JOtZtz+OW/HxV(4>gH+Bl%Fr*,0iN,0|K^CG4"
 b"S]i;_0bjpc{TMlfoHkorU>,(vQ.BE2Ev1-aHPmY'=p)+RzgZ(Zg+*Y&]3CK4*GDoFa)!{E112K{dT%iJ{buTHCjSJI3YxLa|*q;/w.Sj{U?8.f`qS_sSgw^%"
 b"YU0l_HrU1Y(W]PQ07(DY0_6Yo}U7@T#wz0dPS?4A2W:oCLN*&aGyQ=^f$6tpyK$A6b:TPRFL1gT<~O!?)Pe]):7paM8[.nj>8+SOv%Y^S$afH9mf^{Ku:VPH"
 b"wWwH]KX+E93WU=~|vCA}*CJ1h!9F2Yw[btaLVnGM{MW{)6`)a|B5A^*{sX[lpFLV=qL1oZ>D[S-a[_UHr0sSVn(KJ1S'S#s#>17~<#PEz-=QdX{7CxOS7+EV"
 b"@+/mauJ{y7JKL@e!%0m7A;k~!07:sIBh$5Uphc`a'!|Y@%Te(ivZOUM<vW|!K5;exlA(O[*Eor0:e0C((/Uq1_BRx*673,x(tH9Ri(;Y''P~We-DcRk/u>7w"
 b"L)Obkn?>L4z'@Fb:]OWKeSyjy4q@UqTUkFvU&HEN1x^zywGhDd~.`Cb,zvp:i%G%)ADZSEnKQE*Hao{I('v?kQFc`OIi)I$DfuHqJFZk(^Tyd+xx<sZGwz4r"
 b"5<%Ai?zax`eYKJJ,M&^|AP#mK573DB&iM8=r2CzieX4a!l!*L&|V?{+BY2?p|g]'`Xk.d]e2=>J{[@;3Y5jbc2/3(-}h:QqQe=9Iv|Qq/xQ2Cq=79bLz?4(y"
 b"u]d^Wa5f==Vh0e5imiFxns)Iirm}OYTY2OK''oj!'$q#|v@jgAEvIg%ip8;Mt2c^g8_io<NnxmL1PfC{OCIHi,lvKJn3/g,-ABn[;cTq([up8d`[FE:8Waf@"
 b"Q-1XWnnPqIo3L|r?2LXVMv6#6YP~(/o?'=u;%(b`%Sm$C(j]DzLe`M!QCDm:622*?8LR[ZD7BGb({m{);rH$&/Uj'X6FUo`0czewe)j4,{kkl*l'uu{QXJ*h"
 b"OAsc(^dcj/O`6J/KJZz?+blRwO!zIR.gvR[0?B5yOn*O;YEpXT3{TQ4|&Z6D7!R<2-J5b2$aTX=(+?<-203nDMMeBrWKnE,,<H551!~[/0{|SzWpAKMce%/U"
 b"C'_)aDM6}jyg]4#9usF<RoJ/zE=b63|X|&vC.+j!c{LGcpaCA'qeA~n!TsRM+PRkHiqg5:f7F@?,(%LKF4-_CE}h?AIJpA<aq09C2E&lc(-!XQk--?LutX7P"
 b"qFG<z,ZE>X9'7}7&Rv'9Uu&9|xUQSM~~nYY)u/jOZA+0!'BUvgCegEEt&h1hZ+ng3*x=(oE?glku3n_h;ENGnsQ^o03OZE<s=MFoh::ITo)<~!@5&uR?&DR]"
 b"ZJ<QVsaZa}#!,%7US.}U5*zm^0Eyj<IA&m(Q^k$Dbr/@Xdsr+CGX>.s#J,bLd#{/7ip=b{I8%<;x8&b>#gS?)%H>Y.`)]b{=SI{NQg_IH2-p:p0=^:vSQwXq"
 b"7KQe;nSI;]Cp)8MXNbLiX=pFi**p;2lNlQhSAA~oCl.zZ<bYVO[9`W9CB_PBOdNu(Cqr;skR2=hB/O%_0:EvwlD4t'DyxTKZ:jQd!u:cz(d)YUA1.R3/0.dV"
 b"aghXgkAC$x]NlLtNu}y}0Z!#.QIYzhGlJf..7IxAqp>+v;t6CFr:$pDH_1_j>]@*h'e?91.8+KdV|N)9_bOdPfQ#_F{A/>/daxBzhU>GX$Au+#3-@fe9e0p:"
 b"EKeg0LCZvj8C&;I+v:lO4K`i|nE*7k<B<*FB|7TPgA3J>;;~vp|zqPx9kk{O+^;KQKlvu~Vp>J~I^XVx}C-Gs.W}!k}kzqp*1$/mDu#6VZW@1y.3:17(Ksrz"
 b"zOb1<u@~VH%_=;&;J7`;.tbszuYbKr+,_>82'[JOo|IR|TnPoab8YzT|e)6(vseX,S:**Ts/N]03lZ~dU26&_^k5ev@1Jxi$v/0Hy]<m-*Zcy`)7:<k3,b4K"
 b"XW)`]vM~(K|`61CNOYk~@^EYdxv,X<4#hwu[T7FT_AAX1ciK#8+=Q(gmkny2',m-_+Db6N9=z2qTyA9X5R}MT5,)9i!E.A*h$K_5Zhch+GlK_LA>:D@;(Yv-"
 b"ag~.9^+Rt`(BjNOOPBPhfRz.~$6K<K1}z#QC<;eGK_F4jt'2J9}aV&o):'rAw^LAWcX}L$D#Z=Pz+uuL1Bl@u[A82EQ;L=xay#GAoSUaa1Z@7hW738Mqj,Uf"
 b"DndR)%]$SfG%b=[7=1haGN*:7(Ww]HKHg{Wqtb?%ij#=SGjR7w7SaE19#z/}+jx)g:n4[e%,(pCaRTcsx:6cK#~qJ[kB))'9wwNW<ByCL7qJMU.%(CDk].GN"
 b">BCr<}nvJN3@|XtSigsdd+u('Ki]^&^])CKp8<'wVO3,RKIbrVx8/-Q7B?%cYFns*J]W;Uw|oe-N-lL6qfs$;?^XuByJ*8l[Okn[4Eo,Ekk]oLq8m)zH/3Bg"
 b"UA?WTDlsbJb(M::b42:*Ul)oDu)m&;c|k[d~CeWkLmra7kr(<Q;x-tEq#Z7L[[L,83zDP+FA|^*[#gWJ-<Kvt|Q&:&+LSiPLk:37ml9tPfl;*g;s(}Bf?'B}"
 b"WX.o$xB7cv_pg4(2UdU(2Z;CRO,_LCT,s0vRh(a-Nge@9w~j(!'94~GPDm5ZNzbG!b?;YZ!Um*(FeQ|K[Vh>vOu)r>Zl>@r5mQHC-hVb>,}GFxdk4){A/%qG"
 b"h=lDHJ&RK`i:BjV_uMR?Y6,{Fh<Ms/D~NPL,R0VHNJ?0D||&Ss9;5{A$hG_STLF+!H+M,jOtcCP,a`HegBv?/}I>(lPDBg-@L*u6/XJbt_gH}bQF_r_4|A%b"
 b"%--~!*x^}x{/SKUNd``I?5v.h,b1+)YVg0E3<[~+%,pf/fNtflW-&Wzo3JK)~E[K;5<vNDp3x'%Q@nGaTF&S71B6_a|u_odKEsW.<x^E~5HS<3%<<~;yWHnK"
 b"5^yGXH(wP5lX6GW*nJdAO=#LvSh!VTeU3cv*$s?o1O#+Dr!i%nJb:|_a=6n=R0V~Z#ox==IKWZW.-iH4zkJG@hUVN4koshMIX4--?;[x.@:GEKdP+BPLm!f#"
 b"0?><kDp4B)?L2Inm{F@7kb#,j@=XZbs$fJGyKs`^fj?N54.++stmuh#afN5>iuqj!1Yxu[zc||D%x8XkA(v`k<%CY-4xvpM`va$0&L'4j6ile^v?WYjI:5FP"
 b"ttcH-KO?/@if<^P/9#/Ig{y_#H1xWgv]]H)$Z$[q1TfZ&xYzvM'g2MlVA.@#g)4p31aGXd.iY<3<.~rw4<#!ViC:=%,P;v6c$)40UBm=qnw]CU(|:+EC.KO5"
 b"&a?L*^m%u}=$9{qDeVu[U.xHk/AdC?_?%N>Xr.Jyj'+8+^96^?/s@,Gi4lnoG&I'~",
 [1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2, 4, 4, 3, 4, 7, 13, 17, 23, 39, 71, 110, 190, 262, 387, 555, 669, 529, 399, 275, 180, 128, 74, 46, 22, 16, 10, 8, 3, 5, 3, 3, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

BIAS = [-3.292, -2.783, -3.164, -3.924, -4.447, -5.02, -5.793, -6.305, -6.358, -6.308, -6.345, -6.364, -6.392, -6.536, -6.771, -7.018, -7.206, -7.27, -7.204, -7.081, -6.983, -6.917, -6.848, -6.806, -6.886, -7.159, -7.484, -7.747, -7.918, -8.006, -7.975, -7.86, -7.577, -7.57, -8.308, -9.87, -10.095, -10.441, -9.436, -9.519]
SCALES = [0.16, 0.1, 0.12]
MED_F0 = 133.6
F0_SCALE = 25.1
MED_DUR = 22.0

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
      yield min(264,max(69,f)),v,x,rms*(1-.50*max(0,1-left/28)**2)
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
  header = (b"RIFF"+u32(len(pcm)+36)+b"WAVEfmt "+u32(16)+b"\x01\0\x01\0"
            +u32(16000)+u32(32000)+b"\x02\0\x10\0data"+u32(len(pcm)))
  i = 0
  while True:
    name = "gujju_male_voice"+(str(i) if i else "")+".wav"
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
