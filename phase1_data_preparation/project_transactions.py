"""Label-blind structural candidates; labels joined only after candidate creation."""
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CSV=ROOT/'data/amlworld/HI-Small_Trans.csv'
ACCOUNTS=ROOT/'data/amlworld/HI-Small_accounts.csv'

def main():
    df=pd.read_csv(CSV,dtype={'From Bank':str,'To Bank':str,'Account':str,'Account.1':str},low_memory=False)
    df.columns=['time','from_bank','from_acct','to_bank','to_acct','received','rcurrency','paid','pcurrency','format','label']
    df.insert(0,'txid',range(2,len(df)+2))
    # Bank IDs are decimal strings with inconsistent zero padding across files.
    df['source']=df.from_bank.str.lstrip('0').replace('', '0')+':'+df.from_acct
    df['target']=df.to_bank.str.lstrip('0').replace('', '0')+':'+df.to_acct
    df['minute']=pd.to_datetime(df.time,format='%Y/%m/%d %H:%M')
    acc=pd.read_csv(ACCOUNTS,dtype=str)
    acc.columns=['bank_name','bank','acct','entity','entity_name']
    acc['key']=acc.bank.str.lstrip('0').replace('','0')+':'+acc.acct
    txkeys=set(df.source)|set(df.target); accountkeys=set(acc.key)
    join={'transaction_unique_accounts':len(txkeys),'account_unique_keys':len(accountkeys),
          'transaction_accounts_matched':len(txkeys & accountkeys),
          'transaction_accounts_missing':len(txkeys-accountkeys),
          'account_keys_unused':len(accountkeys-txkeys),
          'raw_account_number_overlap':len((set(df.from_acct)|set(df.to_acct))&set(acc.acct)),
          'entity_name_unique_per_entity':bool((acc.groupby('entity').entity_name.nunique()<=1).all())}
    (HERE/'account_join.json').write_text(json.dumps(join,indent=2))
    # Compact transaction projection for reproducible witness lookup.
    tx=df[['txid','time','minute','source','target','received','rcurrency','paid','pcurrency','format','label']]
    tx.to_parquet(HERE/'transactions_projected.parquet',index=False)

if __name__=='__main__': main()
