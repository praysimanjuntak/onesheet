# The referee at 78 places that somebody else chose

Written 27 December 2026, 16:40 WIB, before follow_sheet.py has seen any of these places.

**Why.** At my hundred places the tool is right at 87% when it answers. I had drawn those places myself, by my own rule. Abd Elilah has published a list with a rule of his own: [94 places](https://tauil-abd-elilah.github.io/spiral-fit-repair/places/places_fibres_through_P.csv) in PHerc0139 and PHerc1451 where a hand-traced fibre runs from the common point to one of the two marks. AnonymousCat has run his tracer on them and writes that a OneSheet run is missing.

**The places.** pick78.py takes the 94, leaves out the 16 whose marks are among my hundred, and would leave out the twenty of PHerc1451 that the tool ran before (none is in the list). That leaves 57 places in PHerc0139 and 21 in PHerc1451, the same 78 that AnonymousCat used.

**The question.** The released command (v0.21.0, SHA-256 dccabbc5ade192d199912f3daf46af690e875e77830281ae8c3e8335a31fa6f4), exactly as the page shows it, on Abd Elilah's own lists:
follow_sheet.py SCAN OUT --places PHerc0139_all_places.csv --only ... (scan 20260102150214), and the same for PHerc1451 (scan 20260319101107).

**Claim.** When it answers, it is right at 80% of the places or more.

Also reported, without a claim: how often it gives no answer; each scroll and each unrolling by itself; the 95% interval (places on the same fibre drawn together); the places where AnonymousCat's tracer answers too.

**What I know already.** The right answers are public in Abd Elilah's list, and I have read AnonymousCat's summary (his tracer is right at 13 of 15). Nothing of that goes into the tool, and nothing in the tool changes.

A place at which the tool stops with an error counts as no answer, unless the reason has nothing to do with the place (network, memory). Then it is run again. The numbers go on the page next to those of the hundred, whichever way they come out.

Fixed now: places78.csv 7f39f7f6c45f4b27e7165d994da74cf215d67627770f55c6056fe279527ca84f, pick78.py 73b16071efef17458a39a7e15075ab1848efed131dbcef7b59047705be03558f, score78.py 6cef483c204edc8be29e1ae356bead6a257d54dc35c69c54a45aa0204a280dba, places_fibres_through_P.csv 6d0ed33ea7735498b9475240aa83a0689616e3448d1ee9f54bc902ec7e9a304a, transfer_calls.csv 047d21fae1363de26dcb4afefcb744d5f88241ec71d830e9bfed078fccf6311b.
