"""Chinese research workbook. Reads only verified aggregate outputs."""
from design import *
import xlsxwriter,openpyxl
from xlsxwriter.utility import xl_col_to_name
LABELS=['日内价量相关','尾盘连续封板时长占比','尾盘30分钟成交额占比','首末封单金额变化','一致买入比','尾盘15分钟量比','大单净流入占比','散户净流入占比','成交额对数','当日相对五日成交额','五日价格变化','距上次涨停天数','行业超额封板率','次日开盘缺口']
FIELD=dict(zip(FIELDS,LABELS),full='不删',k6='只留六个核心')
SIDE={'F':'Five','T':'Ten','B':'双头','-':'—'}
ORIG=dict(drop='只删不补',ores='开板次数残差 · 双头',hres='换手 HHI 残差 · Five',turn5='五日均换手 · Five',hf7='七因子 HF 5%',hf2='两因子 HF 3%')
RAW_CN=dict(zip(RAW,['开板次数','首封后成交额占比','收盘相对 VWAP 溢价','行业首封顺序','同业高标','外部分钟因子一','外部分钟因子二','前20日换手 HHI','前5日平均换手率']))
def addname(r):
    if r.code==n.REF:return '基准'
    if r.method in ORIG:return ORIG[r.method]
    return RAW_CN[r.method.split('_')[1]]+' · '+SIDE[r.mode]
def labeled(d):
    d=d.copy()
    if 'code' not in d: d=d.reset_index()
    d['name']=[addname(r) for r in d.itertuples()]
    d['side']=d['mode'].map(SIDE).where(d.removed.ne('full'),'—')
    d['factor']=d.removed.map(FIELD)
    d['keeplabel']=d.core_kept.map({True:'保留',False:'有删减'})
    if 'w' in d:
        d['wlt']=[f'{r.w}/{r.l}/{r.t}' if r.code!=n.REF else '—' for r in d.itertuples()]
    return d
def workbook():
    audit=n.read(OUT/'audit.json'); assert audit['status']=='verified'
    tab=labeled(pd.read_csv(OUT/'all_metrics.csv',keep_default_na=False))
    tests=pd.read_csv(OUT/'inference.csv')
    ci=tests[tests.period=='stage1'][['code','delta_sharpe_low','delta_sharpe_high','p_holm']]
    tab=tab.merge(ci,on='code',validate='one_to_one')
    s2=labeled(pd.read_csv(OUT/'stress.csv',keep_default_na=False))
    f=OUT/'R47_因子删减与替换.xlsx'
    wb=xlsxwriter.Workbook(f)
    wb.set_properties({'title':'一进二策略 | R7 因子删减与替换','subject':'2018–2025 与 2026 年至 7 月 24 日'})
    def fmt(**props):
        return wb.add_format({'font_name':'Microsoft YaHei','font_size':10,'valign':'vcenter',**props})
    title=fmt(font_size=16,bold=True,bg_color='#163554',font_color='white',indent=1)
    note=fmt(bg_color='#DCEFF3',font_color='#143E4A',text_wrap=True,indent=1)
    head=fmt(bold=True,bg_color='#1B6970',font_color='white',align='center',text_wrap=True)
    p='0.00%;[Red]-0.00%;0.00%'
    s='0.0000;[Red]-0.0000;0.0000'
    diff='+0.00%;[Red]-0.00%;0.00%'
    num='+0.0000;[Red]-0.0000;0.0000'
    base=[('code','实验编号',25,''),('side','删减模型',11,''),('factor','删去字段或范围',26,''),('name','新增因子和接入位置',37,''),('keeplabel','双头 K6',12,'')]
    major=[('sharpe','八年 Sharpe',15,s),('cagr','八年年化',14,p),('maxdd','八年最大回撤',16,p),('wlt','年度胜/负/平',15,''),('ret26','2026 收益',15,p),('dd26','2026 最大回撤',17,p)]
    def delta(prefix,title):
        return [(prefix+'_'+k,title+'\n'+v,17,form) for k,v,form in [('sharpe','Δ Sharpe',num),('cagr','Δ 年化',diff),('maxdd','Δ 最大回撤',diff),('ret26','Δ 2026 收益',diff)]]
    plus=[('changes1','八年 Top2\n变化天数',14,'0'),('changes2','2026 Top2\n变化天数',14,'0'),('risk1','八年风险倍率\n变化天数',15,'0'),
          ('delta_sharpe_low','Δ Sharpe\n95% 下限',15,s),('delta_sharpe_high','Δ Sharpe\n95% 上限',15,s),('p_holm','八年增长\nHolm p 值',14,'0.0000')]
    cols=base+major+delta('v7','较 R7')+delta('drop','较只删')+delta('add','较只加')+plus+[('vs_drop','只删对照',25,''),('vs_add','只加对照',25,'')]
    body={}
    sheets=[]
    def make(name,sub,why,data,columns,freeze=3):
        ws=wb.add_worksheet(name);sheets.append((name,len(data)))
        ws.hide_gridlines(2);ws.set_zoom(85);ws.set_tab_color('#257C78')
        ws.freeze_panes(4,freeze);ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0,3)
        end=min(9,len(columns)-1)
        ws.merge_range(0,0,0,end,sub,title);ws.set_row(0,35)
        ws.merge_range(1,0,2,end,why,note);ws.set_row(1,23);ws.set_row(2,23)
        for j,(_,lab,width,_) in enumerate(columns):
            ws.set_column(j,j,width);ws.write(3,j,lab,head)
        ws.set_row(3,37)
        ws.autofilter(3,0,len(data)+3,len(columns)-1)
        for i,r in enumerate(data.to_dict('records'),4):
            ws.set_row(i,23)
            for j,(k,_,_,form) in enumerate(columns):
                band=2 if r.get('code')==n.REF else i%2
                if (band,form) not in body:
                    body[band,form]=fmt(bg_color=['#FFFFFF','#F0F6F9','#D0E8EB'][band],bold=band==2,font_color='#183751',
                                         num_format=form or 'General',align='right' if form else 'left',indent=1)
                val=r[k]
                if pd.isna(val) or val=='':val='—'
                ws.write(i,j,val,body[band,form])
        for j,(k,_,_,_) in enumerate(columns):
            if k.startswith(('v7_','drop_','add_')) and k not in ('drop_code','add_code'):
                ws.conditional_format(4,j,len(data)+3,j,dict(type='cell',criteria='>',value=1e-10,format=fmt(bg_color='#D9F2E9',font_color='#0E604F')))
        ws.set_footer('&L一进二策略    R47&R&P / &N')
    def sort(x):return x.sort_values(['sharpe','code'],ascending=[False,True])
    def show(ids):return tab.set_index('code').loc[list(dict.fromkeys(ids))].reset_index()
    ref=tab[tab.group.eq('full') & tab.method.isin(PRE)]
    a=tab[tab.kind.eq('drop') & tab.single]
    b=tab[tab.preserved]
    c=tab[tab.swap]
    keep=tab[(tab.kind.isin(['candidate','direct'])) & tab.v7_all]
    focus=list(ref.code)+['F11_drop','full_rawF_open','F11_rawF_open','F06_drop','full_rawF_ext2','F06_rawF_ext2','F02_drop','B06_drop','BK6_drop']+list(sort(keep).code)+list(sort(b).head(3).code)+list(sort(c).head(3).code)+list(sort(tab).head(3).code)
    make('重点对比','R47    |    从 R7 删除旧因子，再接入新因子',
         '基准与五个原候选排在前六行。接着列出两组三方对照。F11_rawF_open 在 Five 用开板次数替换五日价格变化，四项均胜过 R7、只删与只加。所有结果均为历史探索。年度胜负按独立重置与 R7 比较，2026 只统计到 7 月 24 日。',show(focus),cols)
    make('完全删一项','14 个字段    |    从全部使用它的模型中删除','只有成交额对数为 Five 专用，其余 13 项从两头同时移除。删开盘缺口时仍保留原有开盘准入规则。差值为方案减 R7，回撤差为正代表回撤收窄。',sort(a[a.whole]),base+major+delta('v7','较 R7')+plus)
    make('分头删减','40 组    |    按模型逐项删除','Five 权重 10%，Ten 权重 90%。双头 K6 列标明两套模型是否完整保留六个核心字段。',sort(a),base+major+delta('v7','较 R7')+plus)
    make('五个候选','215 组    |    删除后沿用原候选接入方式','40 种单删和 3 种 K6 精简，各搭配 5 种接法。筛选“双头 K6”保留且删去字段不等于“只留六个核心”，可查看严格保核单删的 110 组。',sort(tab[tab.kind=='candidate']),cols)
    make('保核同头替换','198 组    |    删一个非核心字段，在同一模型补一个新字段','22 种保核单删 × 9 个候选原始字段。含与“五个候选”表重合的 8 组 Five 换五日均换手。双头同时删时也同时补，不改变模型列数。',sort(c),cols)
    make('年度现金重置','年度收益    |    每年以 30 万元空仓开账','2018–2025 年各自重新建仓和计费。2026 年为 1 月至 7 月 24 日，不计入胜负平。最后两列是年度超额收益中位数与最差值，单位为百分点。',tab,
         base+[('y'+str(y),str(y),13,p) for y in range(2018,2026)]+[major[4],major[3],('median_pp','中位超额',15,'0.00'),('worst_pp','最差超额',15,'0.00')])
    make('买入加20bp','成本压力    |    额外增加 20 个基点买入成本','覆盖原费率八年 Sharpe、年化和 2026 收益均高于 R7 的方案及对照。所有差值和表内同成本 R7 比较。未据此重新选权重。',s2,
         base+major[:3]+major[4:]+delta('v7','较高成本 R7'))
    make('全量506组','完整登记    |    506 个唯一配置','各项差值均按列标题对应的对照计算。百分点差按百分数显示，正值为改善。完整 R7 是所有只删或只加方案的另一侧对照。最后两列给出对照编号。',tab,cols)
    make('字段对照','字段字典    |    原有 14 个与候选 9 个字段','原有核心按 R37 的 K6 定义。候选列若用于同头替换，会随受影响模型一同重训。HF 方案仅按原权重加入独立第三个模型。',pd.DataFrame([dict(i=i,name=FIELD[x],field=x,source=('R7 核心' if x in K6 else 'R7 其他'),side='Five' if i==9 else 'Five、Ten') for i,x in enumerate(FIELDS,1)]+[dict(i=k,name=RAW_CN[k],field=v,source=('外部只读' if k.startswith('ext') else 'R38' if k in ['hhi','turn'] else 'R44 本地'),side='可按头替换') for k,v in RAW.items()]),
        [('i','编码',14,''),('name','经济含义',38,''),('field','原始字段',50,''),('source','来源',19,''),('side','模型',24,'')],1)
    wb.close()
    check=openpyxl.load_workbook(f,read_only=True)
    for sh,count in sheets:assert check[sh].max_row==count+4,(sh,count)
    assert abs(check['重点对比']['F5'].value-1.75183664)<1e-7
    check.close()
    print(f, f.stat().st_size)
if __name__=='__main__':workbook()
