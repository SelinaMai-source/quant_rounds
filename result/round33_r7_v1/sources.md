# Round33 来源与信息时钟

- EAR2 参考 Brandt、Kishore、Santa-Clara、Venkatachalam 的公告回报机制。作者使用紧邻公告的三日异常收益并研究更长的后续窗口。本轮固定为公告后两个交易日、全市场剔除自身、20 个交易日有效期。[论文](https://www.anderson.ucla.edu/documents/areas/fac/finance/santa_clara_surprises.pdf)
- 财报使用 Hermes `equity_report_predisclo.ACT_DATE` 与同发行人的正式主报告日期交叉核对。日期级公告下一交易日才可用，同期含缺失收盘或停牌时保持未知。历史样本和行情使用 ZyQuant 归档及 Round32 已核验的全市场等权日收益，剔除目标股票自身。
- SUE 另外核对原始披露样本。未证明全历史版本完整性，标记为 `PIT_UNVERIFIED`。[大恒科技 2024 年三季报原件](https://static.cninfo.com.cn/finalpage/2024-10-25/1221503766.PDF) · [雷科防务 2021 年年报摘要原件](https://disc.static.szse.cn/download/disc/disk03/finalpage/2022-04-15/d6abe5a4-5700-45f6-bbf1-9f4b6a9ecad5.PDF)
- 解禁研究参考谭浩、吴卫星对解禁事件的研究。提案使用预先可知的解禁股数占 D 日流通股的比例。服务器 Hermes 版本只能证明部分最新记录，AmazingData 授权样本缺少可用的历史公告版本。公开提示的单期样本证明存在曾经计划的通知形式，覆盖不足以构建全历史批次状态。[研究原文](https://www.zgglkx.com/CN/abstract/abstract15995.shtml) · [2018-07-14 公开解禁提示样本](https://epaper.cs.com.cn/zgzqb/html/2018-07/14/nw.D110000zgzqb_20180714_6-B002.htm)
