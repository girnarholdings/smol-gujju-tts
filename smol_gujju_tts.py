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
 b"4ZGrm4N=?/*-AF`ZK&2)%EEE3.t(jlA_.V)VxYPNxRm!F83VbwzjJrh'X8{I.[&):8BLrcW.mVsQ3K6K/#_z6)k#zC=)P<L}^_oVY!/GP938'kx'!w8=Z/Pr"
 b"x`V^EJSfp;1]m(3Q?+x5P=VbXt_]pheP_`<&J+iyQQ2k6GU%^H)%6rS}S0*T1:?B<;~6wwp;ob{{(~9=a|2h[~`^vnNLJP6PpO'q[=~i'-Qeado/[Xx6E*S+"
 b"Z$1(OT|+J..+T&aa&tRJ*h_~E~}A#,ytJqrUW'}mkje8p$:-#ez*z;jPL1q)ou$P&B>VAIQC|%hD#.41ECXNTBN-l+=x*pTOnN-QD|1-aLg#aH97-DUbB&o("
 b"TO1_-Jk],kHns>j17tU@C0la<Hv^Zj&{7Nyyqr$14AE85[/;5wW2NJN1miIGl6F.,<h&SW@`wJ[@nSyEI8$xVJ:y:l;-.7E(S@Lb<+F(y^P8WA@AO]O=US;Q"
 b"btEl%)e_'qXQd**eVh^H<Lm@v~a`HY0x$-rzK48nf!W.Prq+T;eT>4>$@Gu*$Tu:UD[H/qDH8`{4Gn8w}LnAS(<7pGnBFJiUS^{!{d;}>IeQodD9;L2t.I>]"
 b"j<B%ueWHE<uhHss+fQrT5noCDE}!idf#OP~)/f-=aRadB/7]RSMHko<KWXW]G7i).3Tz.U<ffz&1=2cGB.8Y[c<D|6b7Q}Bc8AO-PM]PG<vkxa5hnjtj?k%6"
 b"uxjT|Ua6Tx@jgwWvgb`;`w.@WmZq5oDz3Xj{;rK5>*#B@^eEm@2MaUzJ!WK^]!Y4;}*:Oxb,^h#oW,F.]PG8vN3|G;pcrFAKdjKq'Nq(_{/WCGjC;G$<o$Mb"
 b"8d8NH*;U<,*4`)Wfz'&5#x):qgPMV4fG;<ZQj.ix7HVMGJ*`A0BU7}hk[rX'4dR:&abv&BmZ`*ha5Kh,}:UAy$d?H$z3e+Gb[tG6J|S3qx,P/RCh5r{Nb&sD"
 b"?MQ_N4XYX5u%<e|C>Z0fe|Wgo-,}1@HE+ST&l1M=kIwwq0nRmU7=z>CIdoKB,g}[/[;hF-l{'0N@[zzaU:fe}>WUhCpG5P%GiE8k@RYvNUp|9Cy3MHj/Bw-P"
 b"&SxFBcZJWZl<D7TaTyMVr9b8dRd:6GHfYq5~y?FOUvip^Y+1J+QSk'SNE/ezs/ah]gA5Y2DQ~$@UJbGK-[MF$z^S=bAQjvlsDStbv=?I,l`+4E(mK'4>LSj?"
 b"Q=)=`N9-,y)*vWT'}Blzs(8/uWFE80xT<*j`6:%W]Z%{S-W[S|INC#j)ZffAAY_0yjYdHOHB0u4MlEF0m<?b3/yiswr{yMd,kqbjug$O}.<`Y%J[zWJ(YVtl"
 b"ZIB2,gr|Og9E5dRPIZm~?$'#>%<=A}tDe5v!_[Krz#U;72+TNNaRwOd/CU&n_VG_q?`0T.wSf~+`LjSC<SFFw(2AJDjOHjb[q@PgSyECSLjw@2:GWP6CJo~u"
 b"vPY,*24o!g5{ry#F[}pl*Sw|H]MK]Gh9jRye?bb__RIlxXu/Jz9TUe;+PoHwH@K5>`qiATgQEiB4_M'QhLbE4J[P.jKF,n.)LSrbAc8v$#|~l:4@cJxG6].a"
 b"`8@HCOHBw!j`6{k5eH,lt0;^>g!2EtZ>@ggC}&pxnZ97ROVy;3xVsh;0LcDPl1>X;o&6}V9WsV!Qw+)Z*uH'2J[]:tnX3rU}'wgY#f|:MKBJ.hLEY('v&%&@"
 b"$wLt]Ur(Bz##Z0)_X2f2T-.%.iM9L!m4rtx]jk@4:3q(ydaXB!m@Aq~N_`eeIe.4C9qT!e4+n([jY#jz5NTD$^GxD)j<ER%|~YU=C{*_L~jE`Ml7F6d;xRn&"
 b"w0]F47LT/lqr$BN&WHr.3ARFe/kh+awkwkg?!f1GA]yDbYaX<-tQ~d])hpO$t?,f^d]='JF.ksQ$vkRlm!40GZ(jkgr^hmJkl[hI-Lfv5J({)vwjy1/|'Vxw"
 b".Ye0/^H6.XRvXRET-Pu*><drPs;G/PROh]#0j*_c~B%{Kx^00a^?,m$P5{>rchsA7=ZS&A*TT,>Y2*WMPwVMVv%4j&>IIv@3pq^ZY()G[kuSn1|x$Xv(Z>,U"
 b"@-%Wh1yH{{h{vx%e]KkPVn6Pzuh*IZb-5nYV;Fqu7Bmw?J%ZM/!B?`:8L|;*7DgN'FRsb,$(`x|[,W'!s3%;W~(OK:`?bv`9n)oE:4SfCZ_[)G7$%Z7cfft2"
 b"eNB~!};qQMDyY$9l`'|k8iRW&U:Viv3,eh)CQzx]1z}}70b_Q95MR+gt(EBS8KZ4e5?5=O&&XU(M.LBe~R7alIopTob'GWoTQg,2,PWLVdUrmi0;/8LFGTEZ"
 b"RnAARb;k~bqQ^UplwTIMzAOAdm'%WC6g1@hD5yAQ<}!oeE'A{uGnW;IqQp(*Zzp)5(Q-aSw:PNFF=6|@[Sd'ZY0QQz9&Hmg)b_#TT*%i4KIu4qs,53&)>VpU"
 b"Fo8ZZaab[BO2K&T[Dp,<Z|^7p@RZ/p#W5_b4XsCzT/5G|b'0{/%X=l-:UUA,`t~%COkygAXm$4uzU2+<JnHD4}/1klBBwUo^.asr|_c=jN@Bt=iI^=>r{-d{"
 b">?T5DKdJ~+Qn_TH)f#d9hma&*!fR<o~qIeT_7?B)7HKZQ&,JPC+`g53i>]{$BAAO=I3ELL5dz$B<(-HJ'{zrFdmzr{_jOzmu>lNq=PAuC=wSVf83?K&9!5jZ"
 b"=nD{U1M;hP,)0|C'C%[_=?8AhY~[@($(gY/XWk@{+AE`-U|{sM,ap;w<&O9Fq+;Zi:NW<F1n)eZ(=oXXAq`GB7sum`dK`w}zVX^p;i_mUHR^R^1$<sZ}d[~i"
 b"Bn'Gy];_CQwV$Xb)Y+*mZJ3&/CJ&RlSu15QyV^WHMKF&A!%8wt9i+<HYb1@kVZF/C@jF'bPL3`;JoaL/Hb8Rf'wjhce&Fl[U=^MkbnrH{E|2uJoIc`}d60/k"
 b"-TQ&X@0cd(A(!$-F_Axy*d0QL>$xxwf>c;4*U+8&;Im(C+A=9qYknWt5so=tbv#lsL[g#vL2_GZna17pD7|)kJIci4A'{#ryv77puE%o|yQ*A#:Z}_0#%)K/"
 b"<HG(m6d;=+Oyp{/$+kJB)!>Fz+v+Gski&2`JnEV/,CO~QEF6_uL$4KN1H3_h<_NpT/VB{so@nh%zPLYF-F=ILsp>ERw'V}2]2bXx`.~7[!FJxNtC[+UE$]y("
 b"&U`tIC`=y_l-(OL`|DLc7:@Uz1I.!UTp;%:0d*WN[*exn%HaQvme`cF-MJJTqnN1N*>&@<LvlZ4wN-sr<:i<~W>n.:^0'|<dTl5W<>JBAT<$WyTn(FkS%%s~"
 b",_*vqSUFU$qB%JvUm(Mr-ncD''4J@[U8_Nr#p^(mIg[gNtB>ZFf*PF(6/S!$Jm_mE,/TAh~@kmr^[7j,N5<:O8X):!HG*=i7[j0yj`ZP.wIHO48F@CbO2spV"
 b"_C5o~:1L2MqzluG{a^/p?_z9LakuC[-#'{Nh^,UX>s{}>-=>Q))/QExY=/VEgCh8vCAu?!eH~PR*Az;nVa0a;RgquOC!>dV<XN&0Jkooy}jx49Z38][[G>J,"
 b"XF|tt==k#F)=2_ulG$%)%Y[Xb=:}ndb%D%zR*Kz:]tOw@Cg~WcAIcxz[K)@3zK@,X1bd_<1kX]3sAd^T{;m/uZEnW)]?P436B=abA;U+W]mCayTZy*2@><<R"
 b"R.Y6I5_%9q+1+2SK*'5!m7'jOpt+f_FAv_+A]@/_RHbHz:6DBPqQ,3N]%4r!JwrQa7N+Pi7'T8,iOAg4xW;Ov@|KMT/6]'iPnRgwG:2ZVT3Of9/6^EYmgSBA"
 b"ep>^#'3.4LH5LUL[=<VD[0R]F2!mWiVgf7s^8sEPJSgmWA/cRXSLVGc7P{'9KKlZCme}j%8'd8HX`5?H_8H]9ep]^{ol;>94%:+{CCq-t$xa6^ynSlcV+`20"
 b"^:]vxuBseUAa*,{<kjc!*]N4D4*~LOwnUG'(qzE.atr[[BDi+viV:dR%'hq&ZeV,lcJxi*6:}/ZJOI+:'^sgvDFZmFv?6]eWx!$3M[3/V*KR4M?(?<}q{%i("
 b"Oh~![^}qlTM6F9v[^1&A;o<fCXf?k%4-&fn%Xb!%~DPsB32~Eu*wz/0!XG`#BU&uGUfF1RcRgxeWaNvUKQ1{b~P4u>c9E;U)p1HwdvVoUH@$^vQY$]w[Nx4~"
 b"W4'M=-t}9?z0@lV^rflrS;x)QX^cC_~4$US~sXj(tp:YzzR~B![dslhTx@FXNyyyRF&5>G]pZI;_srGTp490jwCd{X`C-^pN!SMTHBe<@/-`c]jndQ7(61$<"
 b"j+toO$$Nc&$ce+OcE7^&3Sev)w'!Es)J]5B.%j}/;Ms%QnaUg0A>UYI8s'}mFg,6:b|O(kH+PR6rUrD0~Y.&N;6VN_L3/tqtRqR2*`(?BfT}Cf[LPUPj86*I"
 b"t^#ne8q/pC<U$;%$J~Ot<Hv[H/&*7KG_sHtUw?bL9bbu595Ox~C9b&S_@p5hw(FKdYF}AQyb;<,T)U$Vxke_9ZW>R{aRs#N{-B9qasXf+%q#ne/,{9{-IY[N"
 b"!!r>;}yY-=KpmWlyOu32nmRfjL',PVvgY.BjQQU!T'j-k6:9F,S|1A'9d)JfK/eU}{_r-Lx+]S4.p3Xj9CsBOX5<9OV$70Q=Fb|AuloU}eovvmz|F7sujuJ9"
 b")}NTFoLvb:VKAkuOx=nk|b3(iuhysxDP.,2O9ZjS53[nB#0K+yoqK!R`7AWGv^$Mss?1Cm)Uk%Q95]JN*=c.L$|RX3{'TJZb)!NfhnKAqhZNg-Nc|uMge9[["
 b"7jY+UXx`;A6e:T0^U[OU{U:Hu-%W8;C35:1t7-KJxt6Tf=5qj:)~y2X2#]_<;g/<IH'0-8,keVFQJPY!9&#MUcIng)Zd,S6?n#Yr`R1{2>#7X{lMi6qmrv?M"
 b"!cLGiVR8L}M_>mDf~AlbrF<<1r>RS/v]b-D8kixpP:u}M}2-v&oR^iL;%DthLq5f'>j&1Og{^`;CM+BWVqg>mFR3%z:IJ$}sBd@BcUDxQFdkPqw~9:4cP6=`"
 b"p*h9'2/H`fUrc#Go)r:Uvpqkd07^2Nbwy|IfqRK@_@MCvv{Y2<,C}oo4`!B0`=:aUhn,koK~a,(&*5DF&Ls]>mT*T=DcW.tJMYTah+7qF%R8hOL=&(Se3#H<"
 b"c)&{m;az7]/`6iu8w(i)j>0#x]*TE^iF+RU.'o):#Sn0v6uqUSYdl[T4o1dr@qZL-k0vq_FzpI79n2<]?{rOu$TXBuL7PXIv,Bv7_7q_03yi:#Wc9hD:i`zl"
 b"%E7eCb#,InbE,)mTheja5H>#g/h.3~oV<_RbER@Zk(0.zhZ4)aF}7S._cwUxj[V3/u*(y2eXj</7y0}O,<3'EIZlUiSLaOqo0N|=7hE_h+$,x:$*GU{OwOLn"
 b"tSv0>JC,?0[Gk3)VO9QU)HSQ?e-E;:o{76|Cblq?K,F^|=o[4PDYSC^ewQ~}d91+gZqW({C#jWbX~l[OjG,#821ZzVNI?KUZ=p}hTEx{EORRa9hZ~lQ!>w]%"
 b"bMHxZdu31I55[aRnlaL7x1@@gU:3$Cu?hRSirtMJN<)(+:NW({0~sBHi2GHwLavx0!HvQp@&pJ4_REEk?:.:,quX1&qnhEvK<xmo9;g@!r~]uwot'>>7|?z,"
 b"FsdEQ=x:xL=z,?:+:glz{V,y;S|UN{yLq?;>-@_5vZcRv007{1=X(7mTA0(~dP=/Kh*nDE-^;+rb'`''hhPaq5:o:&AQ0^4X9X3;SiAnukLNX($7IrTo==(Q"
 b"Wu^BE5T4efarcTO(ok&@7#4,lDl(p9^-^|1X|,*n#FxAFl(aqf9(O[3&FTm`h'VYF`?GeA~[Nka8k6,OBkl'9/+?:v]_^2sPDJk>0/QwSSw&o&s=UF+|EZ&]"
 b"lRBdUvl:ZDyyy(D?N;q8|nB0v]Y`eCy~!+W%L5dc&HrC+[acR5,is<pQ@-bR,WHB6@q*ZG$F5Q5>eiWUJ4L,_:ov)~.DvZ~;RL:L]ao!CtE,DAcm,2vFpu:]"
 b"~akZ[BLk4TCxJ}C+P$,CR?z$%5]['L^(JdLO;3}SeCWAGhWgrEIt^.|!cFNeR.EJZExu~2]?4JfOxGWjGXg5at#+S-;U$o-iOsFwr^cx_JXzR:c#+V1RW6{L"
 b"O*ab(in]9Df_wPZ],(4.8AqrdwZ94-2@:73[VdirPq&(=SWUrW.BxvLe},zy7)/aMvcbQ$-6#t:b*82*o&Q3jVyY]a0%}{jv!?/I2i_^5x<].H,QL=,I5UO6"
 b"YAXd9:#K_XgR*@n+:lgdevZ*Fdm{i)$Ho#s|JMp!^k`ginC$WIF<0jPj[(j/~F%4v>'#Qx<HyzcPzm*hQ*[jodanSCR@]t%3'I1OSJ@k:He}A3/6.L=fGdH%"
 b"|<|GMY*=pyzIMC(f*+~?1i|`>ib9<2uac/gk8W,D'JP`d9hI9pEk9zySp9UPLxv=1~yS%fmh8n%D~E}/R^`B4Ff&)M_4@yrbvTa0Gp-f$h:Z-O(djEhEr,9s"
 b"&}e%=}SSy#{t>?idPt^g[,g/s|*kYKZ<U*1;hE#aS].nTa-JbiiO)!OR+jv.d><j7cX[El0hoXz.0OqLUPQgOm$]*-dNA-lY;|,W{!X'0HPSVGX!4C!`;^{S"
 b"!6iaz.>_.w:ZMVg8!|-l1,{?E`=6WiUM^ne3O6S;5xxY]m-0*{E/6gY0pf)(VE~SiWSYRy(q(fC6'~^]iGq(uqEZh]DkkC7&b=+k('ytslf,1W!Y~C),C{Do"
 b"G}/7Tgu`Fsv#dHK7@%m-g*+L}~vWRI,8j'J^o{aU?@vOvO6(ypo!zElKp_f+z$T+@CprQim)x;T*+;O<vSLuU2*E$pGcbPm8?;4|IpK}@mQ<8$G`,DQsk-vL"
 b"P5Con^s(2DXr-<{IujfkuWY9WD(T&5o;q]Wh4irikfqDQ:5@LhkbS<.-?=$')a|a?d_&M*1P<QCR$O7=Ys4l5n@4=6&dj5wL/MeNCE;Hd[;(f+ykahXTp%4)"
 b"f[uj7ro5@3eid3m<#Wry^=ar*tnj[9T_@=Zg)&Gmei<a*DMErlm>Jc;9.!aBzD)b^j{)#Kzk_k4y^bs^0C3E.g~8]oQ,^~o2J>p?,ze<I&F,w<{2^G,rh^gM"
 b"bH0,wwb/-YAF#;6e}%8;<8&s<MRopq~(,INVLh]<^rWuL[1/xvWnU_}fWI*pOu)dTi/w.M>ez)QEYpZeCL{!ZZ^.z47:E6axiSyQN#P<wN*8R>*E=:1JyPz{"
 b")uHAj#|jm7'{)R^SEcuZosn8(+F(3-P#d7Kze6D~?v'iJ(BL[']a'-FAKjSw5iG~SEYF<[+_P:v:4q(_E;lDw}^nH]F.UIm8,Qt*eYk24sXc2g~NcoH)@dXN"
 b"u`)*Q(?a58/Gg'VS4#iYKhCm6PNLd<>/+?5LvF#L)d?7}<Gm*QCt>oV=Sdw-[MQX2q+O}.|mq'<Gla'kTL,,GcWMa,7i1?(s$g5?6B'TK8O@#=_CZLlH,VeO"
 b"0Yr}}~5s]=5Re6^1qegCzHCK[1c5}^+oCdO5`9H/4tEc)_f@d~^5dnm:O+->KcvfqWN]Y-`JaH2NF^G|Ny3IH8@@[D(?8?2Ko.EZfJN_jKvyO1e5yL)wxE=k"
 b"(<IX(}mp1;.T-IFcUi&*,qs#6T;+j-j1G}:s>dkrbC}4J{us,P}vQ1k.D?.w=;AL3/U~|[$h*>&^iT1O5cp'4g>>'<6Q%1%@il$*858n1-+RU*VZ>Z|aQxaw"
 b"NMD~Oko^R#1!6H'FmllG3iyX<<a%EcnCYk>/]dW`_=K<gx7($Y7]+$7mC.,CIh8)Xl}we>sQgUa-CAEj6>J?X`x:*M:%$k-3wJBe@'>GOj.Gg+N>HOo50UC|"
 b":A~+O`=gLE)SMP=Iy5rXfJjMzv5$B9$J[[4%/C3SQ?3q0*Dk?{Tn2^-Awcrx^A@+1E-dAY8]j6@IC_K.$(E=P95Bp-{ulotOdiAU0+?78;/RvJe.pB}tg&ep"
 b"0Qdx8Ft`95.mTI7bNdu;oY`BRIPYL9}dj7zAJVN)]$/U@BXjIF^6lb7(~Y*7rx6gp>$dSMK534^awqFk+_Rhd&I%n$q<21km[LgIQKoX&v/.i:byY+0|c1Z*"
 b"ZhVBlV?fFNA=@1k_c}>{|8.HE}38WK8uc(j0)?$saJOi>G5X!p&WI[4)>^j9D|5La:P90&aKOKJ/HH6?Hh3dcL&~9oqH3:@[`@]|>Qw?:#2Y&Wtsxf~^u?*K"
 b"RonFRRC#'eW-~tq;?izzB6Jq#r$(4Tu4w84z<QH6Te.`IH@_~Krt4Gg2*V!?zjD6i,v)6i}bdl^*ukBMs9.9[+CZ|,GLj>:@UH3eBW!ZBI?DH2n+zxTPt$,k"
 b"t;]q(76po$kvT->H,^<-q_NAl%e9E/Wwa`/Rx|'E8&o>IS0a_s5/WkD[>P&+2bcBa&q2Gl[giDydW)e6TVZ:aq1!Q=yD-`k~f&u8d=6F;=U|U|I7VjA,0vu5"
 b"VO*x)+b8m;6rSP@!vy-#^G{^'U1|d.fWJT<gi@%B5i}vJH~G[6n-9w2vU+`BTo~y%hg7cX),sz=n*An&t6l`bA8371F-#mC_GZ50g`wQk7&'YPn-??4*I^!="
 b"}I<nALyS@Rx6Px60Y}l+pMW2s2$G)6_&KV[[`})EQ2e|dG}]7lK-.x+>QBy`G9YLH$E{SzxtF<>T0Z*fiSez''awb49Q[5;2dS(q?UsWQ>@K-{rK$h,N2s~u"
 b"l'lV>1#Ddxhu+JdfvWfJ5zn_d-2$sM{>vJ_J]5We+(yz%#,O-2vT2C24~F9Ni?)&_'Vb:8Ra[rqQYXThPhN56bNr,^leJO%B_yjp8Q]($e)tR|-*dVzxP})$"
 b"QmvgIrK=@D&61*x&BE={S(=w}TZC_5Taz6$EqTL%J4L2aqy0*&UYXrG?w~:Y~=@=2sy4s[>7~>?V)NIDG^LyDS:OYG!sIJ5t^Nwen{]e[=-!AJ6P|_||KTdy"
 b"x_vf.;y6qmbZ^I{1>uq,{j$|UJ{/TVo8Y*+^w`>gV!w;pb3pxFPzb=vUUFi&yNm^O0ub>va>&",
 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 1, 1, 5, 3, 3, 5, 7, 10, 16, 27, 40, 71, 98, 177, 260, 396, 530, 686, 515, 399, 296, 211, 113, 65, 44, 26, 21, 13, 7, 3, 4, 4, 5, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

BIAS = [-5.312, -3.881, -3.124, -3.513, -4.361, -4.995, -5.505, -6.151, -6.818, -7.232, -7.339, -7.423, -7.583, -7.69, -7.675, -7.633, -7.704, -7.92, -8.209, -8.496, -8.686, -8.731, -8.629, -8.473, -8.342, -8.247, -8.154, -8.064, -8.026, -8.072, -8.227, -8.464, -9.348, -9.187, -9.068, -8.861, -8.878, -9.93, -9.325, -9.412]
SCALES = [0.16, 0.1, 0.12]
MED_F0 = 228.2
F0_SCALE = 51.8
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
      yield min(360,max(105,f)),v,x,rms*(1-.50*max(0,1-left/28)**2)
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
