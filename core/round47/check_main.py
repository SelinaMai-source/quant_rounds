from analysis import *
from history import verify
for _ in range(160):
    if (OUT/'receipts_main.csv').exists():break
    time.sleep(3)
else:raise ValueError('Main incomplete')
verify()
verify(True)
a=TABLE[TABLE.method.isin(PRE)]
df,mat=readMetrics(list(a.index))
tab=matched(df)
tab.to_csv(OUT/'main.csv')
for tag,r in [('single',tab[tab.single & tab.kind.eq('drop')& (tab.sharpe>df.loc[n.REF,'sharpe'])]),('reference',tab[tab.group.eq('full')]),
             ('both',tab[tab.v7_both]),('highSharpe',tab.nlargest(14,'sharpe')),('F06',tab[tab.group.eq('F06')])]:
    print(tag,r[['removed','sharpe','cagr','maxdd','w','l','t','ret26','dd26','add_long','drop_long']].to_string())
print(tab[tab.preserved].groupby('method')[['v7_long','v7_both','v7_all','add_long','drop_long','add_both','add_all']].sum())
