"""Finite daily-bar hypotheses. Each formula operates on one instrument, oldest to newest."""
import re

def recipes():
    bank={}
    def add(name,family,w,expr,hypothesis):
        fields=sorted(set(re.findall(r"df\['([a-z_]+)'\]",expr)))
        assert name not in bank and fields and 1<=w<=61
        bank[name]=dict(family=family,definition=dict(fields=fields,window=w,kind='STOCK_CROSS_SECTIONAL',
            dependency='finite',clock='close',stock_scope='instrument',mechanism=hypothesis,
            code="def factor(df):\n    return "+expr+"\n"))
    r="(df['close']/df['pre_close']-1)"
    g="(df['open']/df['pre_close']-1)"
    intr="(df['close']/df['open']-1)"
    amp="((df['high']-df['low'])/df['pre_close'])"
    low="(df['low']/df['pre_close']-1)"
    wick="((df['high']-df['close'])/df['pre_close'])"
    tw="df['turnover_rate']"
    money="df['amount']"
    premium="(df['close']*df['volume']/df['amount'].where(df['amount']>0)-1)"
    pos="((2*df['close']-df['limit_up']-df['limit_down'])/(df['limit_up']-df['limit_down']))"
    valid="((df['limit_down']>0)&(df['limit_up']>df['limit_down'])&(df['limit_up']>=df['close'])&(df['limit_down']<=df['close']))"
    signed=lambda x:f"(-{x}*{x}.abs()**3)"
    for lag,tag in [(0,'d'),(1,'pre')]:
        a=f"({signed(pos)}.where({valid})).shift({lag})"
        b=f"({signed(r)}.where({valid})).shift({lag})"
        t=f"{tw}.shift({lag})"
        roll=t+".rolling(20)"
        add('lpi_'+tag,'tails',20+lag,a+'.rolling(20,min_periods=10).mean()','Reversal following an extreme normalized close inside the legal daily trading band.')
        add('signed4_'+tag,'tails',20+lag,b+'.rolling(20,min_periods=10).mean()','Unscaled signed fourth return moment on the same valid observations as the band measure.')
        add('tsc_'+tag,'turn',20+lag,f"-{roll}.max()/{roll}.mean().where({roll}.mean()>0)",'Lower single-session turnover concentration may indicate persistent participation.')
        add('hhi_'+tag,'turn',20+lag,f"({t}**2).rolling(20).sum()/{roll}.sum().where({roll}.sum()>0)**2",'Aggregate concentration across all turnover shares controls for peak concentration.')
    for key,x,group,reason in [
        ('gap',g,'gap','Overnight repricing'),('body',intr,'bar','Intraday price pressure'),
        ('trough',low,'bar','Intraday selling pressure'),('range',amp,'vol','Trading range'),
        ('premium',premium,'vwap','Closing premium to traded value per share'),
        ('turn',tw,'size','Share turnover'),('cash',money,'size','Cash liquidity')]:
        add(key+'_d',group,1,x,reason+' on the observation date may measure participation or exhaustion.')
    for k in (5,20,60):
        window=lambda x:f'{x}.shift(1).rolling({k})'
        for key,x,group,reason in [('range',amp,'vol','Amplitude'),('wick',wick,'supply','Overhead supply'),
                ('gap',g,'gap','Overnight demand'),('body',intr,'bar','Intraday drift'),
                ('premium',premium,'vwap','Closing pressure'),('turn',tw,'size','Turnover'),
                ('cash',money,'size','Cash liquidity'),('drift',r,'trend','Drift')]:
            add(f'{key}_p{k}',group,k+1,window(x)+'.mean()',reason+' persistence over prior sessions.')
        add(f'vol_p{k}','vol',k+1,window(r)+'.std()','Realized volatility prior to the observation date.')
        add(f'down_p{k}','vol',k+1,window(f'({r}.clip(upper=0)**2)')+'.mean()','Prior downside semivariance may distinguish selling pressure from trend.')
        add(f'peak_p{k}','tails',k+1,window(r)+'.max()','Recent peak daily return is a simple lottery-demand control.')
        add(f'floor_p{k}','tails',k+1,window(r)+'.min()','Recent worst day measures negative tail risk.')
        add(f'eff_p{k}','trend',k+1,window(r)+'.sum()/('+window(r+'.abs()')+'.sum()+1e-12)','Signed path efficiency measures directional persistence.')
        add(f'impact_p{k}','liquidity',k+1,window(f'({r}.abs()/{money}.where({money}>0))')+'.mean()','Absolute movement per unit of traded value proxies price impact.')
        for key,x,group in [('turn',tw,'shock'),('cash',money,'shock'),('range',amp,'vol')]:
            add(f'{key}_shock{k}',group,k+1,x+'/('+window(x)+'.mean()+1e-12)','Current value relative to prior average measures intensity surprise.')
    return bank
