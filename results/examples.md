# Qualitative examples (test set, C0 seed 1 vs C5 seed 1)

All German sentences are copied from `runs/c0_manual_seed1/eval_test/` and `runs/c5_all_gated_seed1/eval_test/` (beam 4, lower-case as in PHOENIX-2014-T). English lines are an **automatic translation** of the German by Helsinki-NLP/opus-mt-de-en (display only; they can add their own errors). Scores are sentence-level chrF.

**Selection rule (fixed before reading the sentences):** among test sentences with 6–16 reference words and non-empty outputs, outside the negation subset: the 2 with the largest chrF gain of C5 over C0 and the 2 with the largest loss. Negation: the 2 sentences of the 9-sentence negation subset with the highest average chrF of the two systems (the most readable ones).

## C5 better than C0

### Example 1: `04December_2009_Friday_tagesschau-833`

| | German | English (automatic) |
|---|---|---|
| Reference | und nun die wettervorhersage für morgen samstag den fünften dezember | and now the weather forecast for tomorrow Saturday the fifth December |
| C0 (hands only) — chrF 18.3 | morgen erwartet uns noch eine mischung aus sonne und wolken | tomorrow another mix of sun and clouds awaits us |
| C5 (all cues, gated) — chrF 88.1 | und nun die wettervorhersage für morgen samstag den siebenten dezember | and now the weather forecast for tomorrow Saturday the seventh December |

### Example 2: `18April_2011_Monday_tagesschau-1314`

| | German | English (automatic) |
|---|---|---|
| Reference | und nun die wettervorhersage für morgen dienstag den neunzehnten april | and now the weather forecast for tomorrow's Tuesday the nineteenth april |
| C0 (hands only) — chrF 20.2 | am tag vierzehn grad im norden und sechzehn grad im nordosten | on the day fourteen degrees in the north and sixteen degrees in the north-east |
| C5 (all cues, gated) — chrF 83.4 | und nun die wettervorhersage für morgen dienstag den vierten april | and now the weather forecast for tomorrow's Tuesday's fourth april |

## C0 better than C5

### Example 3: `19April_2010_Monday_heute-782`

| | German | English (automatic) |
|---|---|---|
| Reference | jetzt wünsche ich ihnen noch einen schönen abend | now I wish you a nice evening |
| C0 (hands only) — chrF 100.0 | jetzt wünsche ich ihnen noch einen schönen abend | now I wish you a nice evening |
| C5 (all cues, gated) — chrF 18.0 | liebe zuschauer guten abend | dear viewers good evening |

### Example 4: `17May_2010_Monday_heute-5577`

| | German | English (automatic) |
|---|---|---|
| Reference | jetzt wünsche ich ihnen noch einen schönen abend | now I wish you a nice evening |
| C0 (hands only) — chrF 100.0 | jetzt wünsche ich ihnen noch einen schönen abend | now I wish you a nice evening |
| C5 (all cues, gated) — chrF 33.0 | schönen abend noch | Have a nice evening |

## Negation

### Example 5: `07April_2010_Wednesday_heute-1630`

| | German | English (automatic) |
|---|---|---|
| Reference | in den nächsten tagen wird das dann nicht mehr der fall sein dann wird es insgesamt ein bisschen kühler vor allen dingen zum wochenende hin | in the next days that will then no longer be the case then it will overall be a bit cooler before all things to the end of the week |
| C0 (hands only) — chrF 22.4 | in den kommenden tagen tagen erwartet uns wechselhaft wechselhaft wechselhaft geht es dann auch weiter | in the coming days expect us changeable changeable changeable it goes on |
| C5 (all cues, gated) — chrF 41.0 | und die nächsten tage werden dann insgesamt etwas kühler die luft aber am wochenende wird es deutlich kühler werden | and the next days will then become a bit cooler overall the air but at the end of the week it will become much cooler |

### Example 6: `04May_2011_Wednesday_heute-3991`

| | German | English (automatic) |
|---|---|---|
| Reference | allerdings sie sehen die regenwolken die erreichen mitteleuropa nicht | but they don't see the rain clouds reaching Central Europe |
| C0 (hands only) — chrF 23.6 | in der zweiten nachthälfte lockert es von westen auf und morgen wird es später wieder freundlicher | in the second half of the night it loosens up from the west and tomorrow it will be more friendly again |
| C5 (all cues, gated) — chrF 33.9 | am mittwoch ziehen von westen regenwolken heran die sich wieder zurück auf | on Wednesday draw from the west rain clouds that rise up again |

## Negation words in all 9 negation-subset sentences

| Video | Reference | C0 has negation word | C5 has negation word |
|---|---|---|---|
| `07April_2010_Wednesday_heute-1630` | in den nächsten tagen wird das dann nicht mehr der fall sein dann wird es insgesamt ein bisschen kühler vor allen dingen zum wochenende hin | no | no |
| `20September_2010_Monday_heute-2930` | heute nacht noch nicht so ganz da haben wir noch ein bisschen mit regen zu kämpfen an den küsten | no | no |
| `04May_2011_Wednesday_heute-3991` | allerdings sie sehen die regenwolken die erreichen mitteleuropa nicht | no | no |
| `04May_2011_Wednesday_heute-3995` | denn auch morgen gibt es also keine schauer mehr stattdessen viel sonnenschein da freuen sich die meisten natürlich drüber | no | no |
| `22November_2011_Tuesday_heute-4646` | und das wird auch am wochenende nicht passieren | no | yes |
| `21November_2011_Monday_heute-5428` | sonst war es vielleicht nur mal sprühregen der aber gar nicht zu buche geschlagen ist | no | no |
| `11May_2010_Tuesday_heute-5994` | und so warm mit zwanzig grad wird es nicht mehr in den nächsten tagen | no | no |
| `09June_2010_Wednesday_heute-8260` | die kommende nacht teilweise nicht unter zwanzig grad in einigen städten | no | yes |
| `11December_2010_Saturday_tagesschau-8669` | und daran ändert sich auch am mittwoch nichts bei minus neun bis minus ein grad | no | no |
