# How often is the referee wrong? A hundred places

Written 26 December 2026, 21:45 WIB, before follow_sheet.py has seen any of these places.

**Why.** The page says that follow_sheet.py --places gives the same answer as AndreasHad's eye at 9 of 11 places in PHerc1451, and never the opposite. But those eleven were the places that a person could decide by eye, so probably the easy ones. This evening I looked at AnonymousCat's forty walks again. 21 of them pass a place where the fibre itself lies on one of two unrollings and clearly not on the other. There our surface goes with the right one at 13, with neither at 5 and with the wrong one at 3 (9.4 um scan, no plan). People may use the command on whole lists, so they should know how often it errs.

**The places.** Abd Elilah's list of 9,811 places where his unrolling of PHerc0139 and AndreasHad's part ([PHerc0139_all_places.csv](https://tauil-abd-elilah.github.io/spiral-fit-repair/places/PHerc0139_all_places.csv), SHA-256 ea645cfb5ab4...). The judge is people again: the 620 fibres that the team's annotators traced by hand in this scroll. A fibre decides a place if it runs along one mark on its sheet (at most 0.22 mm along it and 28 um across) and at least 66 um across from the other mark. 236 places are decided this way. 5 more are decided both ways, and left out. draw100.py takes 100 in the order of a hash, one per fibre, none within 2.2 mm of a start I had used before. At 50 of them the fibre lies on AndreasHad's sheet, at 50 on Abd Elilah's. That came out by chance. AndreasHad's unrolling had used fibres, so this test says nothing about which of the two is better.

**The question.** P is a point on the fibre, 1.03 mm before the place. The tool gets P and both marks, as from any list, and answers with one of them or with none. The command is the released one (v0.21.0, SHA-256 dccabbc5ade192d199912f3daf46af690e875e77830281ae8c3e8335a31fa6f4) with the 2.4 um scan 20260102150214 that the page names:
follow_sheet.py SCAN OUT --places hundred.csv

Fixed now: hundred.csv 282f60657fa3940a60ad543964edddb30a985052cae324ed8b356e59e9a53fa5, hundred-truth.json 7796633071915b3a8bf6442d575baf29fa4a09056ae4efcf37f3aa6bb9b18c98, draw100.py ea4fcdca1e182c3b362c73dbedc83036787aaa0931a0821dfa67d825759827d8, score100.py e828a4669af2cf2f7e1ad8459800d78b67cf1cbb2860b2fe8ee9fe811cab4820.

**Claims.**
1. When it answers, it is right at 80% of the places or more.
2. It has no favourite: both where the fibre lies on AndreasHad's sheet and where it lies on Abd Elilah's, the right answers are at least three times as many as the wrong ones.

Also reported, without a claim: how often it gives no answer, the 95% interval (places drawn again), and the result where its six runs agree and where they do not.

A place at which the tool stops with an error counts as no answer, unless the reason has nothing to do with the place (network). Then it is run again.

The numbers go on the page and into the README next to the 9 of 11, whichever way they come out.
