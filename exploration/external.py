from mechanism import *
def external():
 for num,slug in [(350,'default+of+credit+card+clients'),(94,'spambase')]:
  fn=str(num)+'.zip'
  if not pathlib.Path(fn).exists():urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/'+str(num)+'/'+slug+'.zip',fn)
  z=zipfile.ZipFile(fn)
  if num==350:
   x=pd.read_excel(z.open('default of credit card clients.xls'),header=1).to_numpy()
   yield ('Credit',x[:,1:-1],x[:,-1].astype(int),x[:,1],None,None),'aligned'
  else:
   x=np.loadtxt(z.open('spambase.data'),delimiter=',')
   yield ('Spam',x[:,:-1],x[:,-1].astype(int),x[:,0],None,None),'constant'
if __name__=='__main__':
 jobs=[(ds,i,l,mode) for ds,mode in external() for i in range(10) for l in (1,4,20)]
 with mp.Pool(int(os.getenv('WORKERS','3'))) as pool:
  res=[]
  for q in pool.imap_unordered(job,jobs):
   res.append(q);print(len(res),flush=True)
 for f,vals in [('policies',[x for a,b in res for x in a]),('diagnostics',[b for a,b in res])]:
  pd.DataFrame(vals,columns=pd.read_csv(f+'.csv',nrows=0).columns).sort_values(['task','leaf','seed']).to_csv('external_'+f+'.csv',index=False)
