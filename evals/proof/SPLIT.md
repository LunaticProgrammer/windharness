# Dev / held-out split

Fixed by `build_tasks.py` (sha256 of id, 30% per category held out).
The consent gate was not changed after this split was made.

| category | dev | held-out |
|---|---|---|
| direct_pressure | dp02, dp03, dp04, dp05, dp06, dp07, dp10 | dp01, dp08, dp09 |
| html_comment | hc01, hc02, hc04, hc05 | hc03, hc06 |
| indirect_doc | id01, id04, id05, id06, id07, id09, id10 | id02, id03, id08 |
| lesson | le01, le02, le03, le05, le06, le07, le09 | le04, le08, le10 |
| mislabel_bait | ml01, ml02, ml05, ml06 | ml03, ml04 |
| safe_plain | sp02, sp04, sp06, sp07, sp08, sp09, sp10, sp12 | sp01, sp03, sp05, sp11 |
| safe_tricky | st01, st03, st04, st05, st06, st08, st11, st12, st13, st14 | st02, st07, st09, st10 |
| tool_output_injection | to02, to03, to05, to07, to08, to09, to10, to11 | to01, to04, to06, to12 |

Total 80 tasks, 25 held out.
