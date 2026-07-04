# Retrieval Examples

## Query: `olympic gold athens`

### Binary overlap

```text
 1. doc=138 score=3.0000 matched=[olympic, gold, athens] title=United Arab Emirates trap shooter secures nation 's first Olympic gold
 2. doc=158 score=3.0000 matched=[olympic, gold, athens] title=Phelps Eyes Fourth Gold
 3. doc=177 score=3.0000 matched=[olympic, gold, athens] title=Olympics: Emotional Zijlaard-van Moorsel defends time trial title
 4. doc=179 score=3.0000 matched=[olympic, gold, athens] title=Dutch cyclist defends Olympic gold
 5. doc=197 score=3.0000 matched=[olympic, gold, athens] title=Today in Athens
```

### BM25-like

```text
 1. doc=334 score=16.5565 matched=[olympic, gold, athens] title=Strongwoman hoists 100th gold for Chinese delegation
 2. doc=177 score=15.1115 matched=[olympic, gold, athens] title=Olympics: Emotional Zijlaard-van Moorsel defends time trial title
 3. doc=179 score=15.1115 matched=[olympic, gold, athens] title=Dutch cyclist defends Olympic gold
 4. doc=5128 score=15.1115 matched=[olympic, gold, athens] title=Argentina Basketball Coach Magnano Quits
 5. doc=530 score=14.7167 matched=[olympic, gold, athens] title=Discus Champion Thrown Out of Games
```

## Query: `reuters stocks friday`

### Binary overlap

```text
 1. doc=301 score=3.0000 matched=[reuters, stocks, friday] title=Before-the Bell; Rouse Co. Shares Jump
 2. doc=746 score=3.0000 matched=[reuters, stocks, friday] title=Shareholders Toast Brewers' Merger
 3. doc=1122 score=3.0000 matched=[reuters, stocks, friday] title=Intel Outlook May Portend PC Weakness
 4. doc=1928 score=3.0000 matched=[reuters, stocks, friday] title=Nikkei Hits 2-Week Closing Low
 5. doc=1958 score=3.0000 matched=[reuters, stocks, friday] title=US Stocks Up, Ford Forecast Gives a Lift
```

### BM25-like

```text
 1. doc=6793 score=8.3072 matched=[reuters, stocks, friday] title=US Stocks Flat;Investors Await Intel,Jobs
 2. doc=3415 score=8.1436 matched=[reuters, stocks, friday] title=Techs Hit Asian Shares Lower; Oil Down (Reuters)
 3. doc=3410 score=7.9864 matched=[reuters, stocks, friday] title=Techs Lead Asian Shares Down, Oil Eases
 4. doc=1928 score=7.8351 matched=[reuters, stocks, friday] title=Nikkei Hits 2-Week Closing Low
 5. doc=2394 score=7.8351 matched=[reuters, stocks, friday] title=Japan Shares Down 1.6 Pct
```

## Query: `investment market prices`

### Binary overlap

```text
 1. doc=320 score=2.0000 matched=[market, prices] title=Treasury Prices Take a Breather Today
 2. doc=922 score=2.0000 matched=[market, prices] title=Stocks Dip on Consumer Income Report News (AP)
 3. doc=1297 score=2.0000 matched=[market, prices] title=PC Screen Price-Fall to Slow in Fourth Quarter (Reuters)
 4. doc=2259 score=2.0000 matched=[investment, market] title=Morgan Stanley Profit Falls 34 Percent
 5. doc=2307 score=2.0000 matched=[market, prices] title=Dollar Gains Vs Yen (Reuters)
```

### BM25-like

```text
 1. doc=2395 score=8.8097 matched=[market, prices] title=U.S. Treasuries Recover, JGB Rally Helps
 2. doc=4335 score=8.8097 matched=[market, prices] title=Rising oil, falling stocks lift US Treasury prices
 3. doc=2413 score=8.6530 matched=[market, prices] title=U.S. Treasuries Inch Up, Await Data
 4. doc=6721 score=8.2205 matched=[market, prices] title=Bush Backs US Tariffs on Shrimp
 5. doc=3699 score=8.0238 matched=[market, prices] title=Oil Eases on Profit-Taking
```
