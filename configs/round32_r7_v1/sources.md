# 研究机制与数据源

- P1 参考机制来自 Chen、Xu 与 Wang（2023）的中国转债订单失衡研究。这里使用同发行人日收益残差作为新代理。[论文 DOI](https://doi.org/10.1016/j.pacfin.2023.102026)
- 可转债分别从 Hermes `md_security` 双边历史证券主表及 AmazingData `get_kzz_issuance`、`get_kzz_suspend`、`query_kline` 日频接口获取。使用此前已归档的 Hermes A 股上市与发行人映射。Tushare 提供转债基础和日线接口说明，服务器未配置对应授权。[转债基础](https://tushare.pro/document/2?doc_id=185) · [转债日线](https://tushare.pro/document/2?doc_id=187)
- 付息缺失处理依据公开募集条款及独立实例，实际屏蔽窗口与价量单位见 [可得性规则](availability_policy.md)。[深交所原始公告示例](https://disc.static.szse.cn/disc/disk03/finalpage/2026-07-16/d2185280-51ad-4933-bf33-d716163bea2e.PDF) · [隆22转债付息公告](https://epaper.cs.com.cn/zgzqb/html/2024-12/30/nw.D110000zgzqb_20241230_3-A04.htm)
- P2 检查 Hermes `equ_float_sub`、`equ_float_excit_sub`、`equ_shares_float`、`equ_ipo_share_float`、`equ_reform_share_float` 的物理记录和公告日。AmazingData `get_equity_restricted` 用作独立口径核查。Tushare 的解禁公告接口说明用来确认参考字段。[Tushare 限售股解禁](https://tushare.pro/document/2?doc_id=160)
- P3 采用已核验 Hermes 日线与历年上市范围。固定日频 120 个交易日和 4 个日频滞后，是 Hou 与 Moskowitz 周频方法的日频适配。[论文 DOI](https://doi.org/10.1093/rfs/hhi023)
