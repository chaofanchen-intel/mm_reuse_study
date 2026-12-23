import re,sys
h=open('../g6_deep_dive.html').read()
head=h[:h.index('<body')]+'<body><div class="wrap">'
a,b=sys.argv[1],sys.argv[2]
i=h.index(f'id="{a}"'); i=h.rfind('<',0,i)
j=h.index(f'id="{b}"') if b!='END' else len(h); j=h.rfind('<',0,j)
open(sys.argv[3],'w').write(head+h[i:j]+'</div></body></html>')
