# Round31 因子来源

- **P1** 采用公司自身过去八个同季度净利润差构造均值与样本标准差，在正式披露后下一交易日开始按 20 个交易日衰减。合并单季归母净利润与事件时点是本轮约束。[东方证券《业绩超预期类因子》，2018-05-18](https://qiniu-images.datayes.com/tolishuai/0703.1.pdf) · [Ball、Sadka 与 Sadka，2009](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1475-679X.2009.00351.x)
- **P2** 原文以过去十二个月剔除最近一月的累计收益作为 PRET，ID 用累计收益符号乘以负收益日与正收益日占比之差。本轮保留该方向，用一进二信号日前 60 个交易日的 `−R60 × ID60`，并用同掩码、同接入方法的 RET60 对照。[Da、Gurun 与 Warachka，Frog in the Pan](https://academicweb.nd.edu/~zda/Frog.pdf)
- **P3** 原文分别在日内构造成交量与超前、滞后分钟收益的相关。本轮在首触前同一批配对上求两个相关之差，保留有符号收益和原始分钟成交量。[广发证券《高频价量数据的因子化方法》表 8](https://asset.quant-wiki.com/pdf/%E5%B9%BF%E5%8F%91%E5%A4%9A%E5%9B%A0%E5%AD%90%E7%B3%BB%E5%88%9741%EF%BC%9A%E9%AB%98%E9%A2%91%E4%BB%B7%E9%87%8F%E6%95%B0%E6%8D%AE%E7%9A%84%E5%9B%A0%E5%AD%90%E5%8C%96%E6%96%B9%E6%B3%95.pdf#page=14) · [DolphinDB 高频行情低频化因子库](https://docs.dolphindb.com/zh/tutorials/hf_to_lf_factor.html)
