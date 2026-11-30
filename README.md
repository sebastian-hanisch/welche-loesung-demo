# Welche Lösung bekommt man? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-welche-loesung-demo.streamlit.app/)**

Konzept-Demo zur Reihe „Probabilistische Methode“ (Themenfeld „Zufall als Verfahren“) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Gegenstand ist das **Neuziehen verletzter Bedingungen** (Verfahren von Moser und Tardos): nicht, ob es eine Lösung findet, sondern **welche Lösung wie oft** herauskommt. Beispiel ist ein Netz aus 3 × 3 Kreuzungen und 12 Straßen, jede Straße eine Einbahnstraße mit zufälliger Richtung. Das Netz ist ein ausgedachtes Bild, keine Verkehrsplanung; alle Modelle und Daten sind ausgedacht oder selbst gerechnet.

## Warum dieses Problem

Beide Leitfragen der Reihe: **Wie kommt man an das heran, was der Zufall zusagt, und wie weit reicht die Zusage? Und was legt die Zusage nicht fest?** Das Neuziehen hat unter der Bedingung des Lokalitätslemmas eine Zusage über die Zahl der Neuziehungen. Welche Lösung wie oft herauskommt, legt diese Zusage nicht fest. Guo, Jerrum und Liu schreiben selbst, dass die Ausgabe im Allgemeinen nicht die gewünschte Verteilung ist.

**Kernaussage.** Schließen sich abhängige schlechte Ereignisse aus, gibt das Neuziehen bei gleichen Münzchancen jede Lösung gleich oft aus. Verbietet man auf dem 3 × 3-Netz zusätzlich Kreuzungen ohne Einfahrt, hängt die Häufigkeit an der Auswahlregel, schon an der Reihenfolge der Liste: In einer Stichprobe von 3 000 gemischten Listen lag der Abstand zur Gleichverteilung zwischen 0,075 und 0,175 (Median 0,135), die zufällige Wahl liegt bei 0,096. In drei Stichproben zu je 3 000 Listen waren 14, 13 und 16 Listen im Abstand fairer als sie; bei 40 dieser 43 kommt dafür die seltenste Lösung seltener. Aufzählen oder alles neu würfeln ist exakt fair.

Voraussetzungen: Münzwürfe mit gleichen Chancen, gleichverteilter Startwurf, dieses Netz, Verteilungen über alle 4 096 Zustände gerechnet. Die Spannen gelten für die genannte Stichprobe; eine Tauschsuche fand Listen von 0,065 bis 0,185.

## Modell

- **Netz:** 3 × 3 Kreuzungen, 12 Straßen. Ein Zustand legt jede Richtung fest (4 096 Zustände).
- **Schlechte Ereignisse:** je Kreuzung „keine Ausfahrt“ (Senke); in der zweiten Bedingung zusätzlich „keine Einfahrt“ (Quelle). 9 bzw. 18 Ereignisse, 352 bzw. 78 Lösungen.
- **Neuziehen:** alles würfeln; solange ein Ereignis eingetreten ist, eines wählen und seine Straßen neu würfeln. **Auswahlregel:** zufällige Wahl (gleichverteilt unter den eingetretenen, in jedem Schritt neu), Liste vorwärts oder Liste rückwärts. „Moser–Tardos“ ohne Regel legt die Ausgabeverteilung nicht fest.
- **Alles neu würfeln (Verwerfen, englisch rejection sampling):** alle 12 Straßen neu, bis kein Ereignis eingetreten ist. Gleichverteilt nach Konstruktion, vorausgesetzt, es gibt eine Lösung.
- **Extremal** (Guo, Jerrum, Liu, Bedingung 5): Zwei Ereignisse mit gemeinsamer Variable können nicht zugleich eintreten. Das gilt mit nur der Ausfahrt-Bedingung; mit beiden Verboten gibt es 24 abhängige Paare, die zugleich eintreten können (Senke und Quelle an Nachbarkreuzungen, je Straße zwei).
- **Fair** heißt: jede Lösung kommt mit Wahrscheinlichkeit 1/Z. **Abstand** ist der Totalvariationsabstand zur Gleichverteilung. „Fairer“ und „schiefer“ vergleichen allein diesen Abstand; bei der seltensten Lösung oder in einem anderen Maß kann es andersherum sein.
- **Listen:** „Zeile für Zeile“ (je Kreuzung erst Senke, dann Quelle), „Spalte für Spalte“, zwei Blocklisten „erst alle Senken, dann alle Quellen“ (zeilen- und spaltenweise), „von außen nach innen“ und gemischte Listen (Fisher-Yates mit dem Listen-Seed). **„Von außen nach innen“ wurde nach Ansicht der Werte ausgesucht** und ist als Folge eingefroren (Kreuzungen 8, 6, 2, 0, 7, 5, 3, 1, 4, je „keine Einfahrt“ vor „keine Ausfahrt“; Nummerierung zeilenweise ab 0). Sie ist nicht als beste Liste bewiesen. Rückwärts gelesen heißt sie von innen nach außen. Bei nur einer Bedingung fallen die Einträge „keine Einfahrt“ weg.

Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App.

## Methodik

- **Berechnete Verteilung** (`wlo_chain.py`): Massen-Iteration über alle 4 096 Zustände in Gleitkommazahlen, bis weniger als 10⁻¹⁴ Wahrscheinlichkeit unterwegs ist (in den Messreihen 10⁻¹²). Rund 10 ms je Liste (Richtwert). Zweiter Rechenweg in den Tests: Simulation in reinem Python, ein zweiter Löser (scipy) und Brüche auf dem 2 × 3-Netz.
- **Stichprobe** (`wlo_sample.py`): echte Läufe, vektorisiert, Zufall nur aus SplitMix64. Es wird nicht aus der berechneten Verteilung gezogen.
- **Test:** Chi-Quadrat-Anpassungstest gegen Gleichverteilung über alle Lösungen, Schwelle 0,01. Die nötige Zahl von Ziehungen für 80 % Trefferchance ist eine Näherung über die nichtzentrale Chi-Quadrat-Verteilung und setzt voraus, dass man alle Lösungen kennt.
- **Sortierung:** nach der berechneten Wahrscheinlichkeit, bei Gleichstand (höchstens 10⁻¹¹ auseinander) nach der Bitfolge der Lösung, nie nach der beobachteten Häufigkeit.
- **„Gleich“** heißt bei berechneten Größen: höchstens 10⁻⁹ auseinander.
- **Vorab gerechnet** (`wlo_frozen.json`, erzeugt mit `python tools/wlo_make_frozen.py`, Vergleich mit `--check`; Stand 2026-11-30): Listenstichproben, Listenfamilien, Tauschsuche, Würfeltabellen, 3-SAT, gierige Regel, feste Straßenfolgen (Seeds ab 900000, vor dem Rechnen festgelegt), gestörte Listen, Rauschen fairer Ziehungen, Trefferchance des Tests.

## Befunde (gemessen, keine Behauptungen)

### Extremal: fair

Mit nur der Ausfahrt-Bedingung (352 Lösungen) gibt jede geprüfte Regel jede Lösung mit 1/352. Erwartet werden 4,548 neu gewürfelte Ereignisse je Ergebnis (= 1601/352, Zustände mit genau einem Ereignis durch Lösungen) und 23,27 gezogene Richtungen. Das ist die Aussage von Satz 8 und 13 bei Guo, Jerrum und Liu; Satz 8 ist für die Fassung formuliert, die alle eingetretenen Ereignisse zugleich neu würfelt. Dass jede Einzelfolge dasselbe liefert, folgt elementar: Zwei gleichzeitig eingetretene Ereignisse haben keine gemeinsame Straße, die Schritte vertauschen. Dieser Fall ist als **Sink-Popping** (Cohn, Pemantle, Propp) bekannt, hier zitiert nach Guo, Jerrum und Liu, §4.1.

### Eine Bedingung mehr: schief, und die Regel zählt

Beide Verbote, 78 Lösungen:

| Regel | Abstand | häufigste (mal fair) | seltenste (mal fair) | gezogene Richtungen | Ziehungen für 80 % Trefferchance |
|---|---:|---:|---:|---:|---:|
| zufällige Wahl | 0,096 | 1,819 | 0,695 | 31,20 | 844 |
| Zeile für Zeile, vorwärts (ebenso rückwärts und Spalte für Spalte) | 0,171 | 1,805 | 0,319 | 31,32 | 257 |
| erst alle Senken, dann alle Quellen | 0,139 | 1,877 | 0,411 | 31,04 | 443 |
| von außen nach innen (ausgesucht), vorwärts | 0,067 | 1,471 | 0,717 | 31,65 | 1809 |
| dieselbe rückwärts (von innen nach außen) | 0,132 | 2,160 | 0,513 | 30,83 | 436 |
| fairste Liste der Tauschsuche | 0,065 | 1,470 | 0,803 | – | 2026 |
| schiefste Liste der Tauschsuche | 0,185 | 2,140 | 0,268 | – | 245 |
| alles neu würfeln | 0 | 1 | 1 | 630,2 | – |

- **Der Abstand ist ein Maß unter mehreren:** Die häufigste Lösung der zufälligen Wahl kommt 1,819-mal so oft wie fair, bei „Zeile für Zeile“ 1,805-mal. Von den 43 gemischten Listen der drei Stichproben mit kleinerem Abstand als die zufällige Wahl haben 40 eine seltenere seltenste Lösung, 6 den größeren Chi-Quadrat-Abstand und keine eine häufigere häufigste. Die ausgesuchte Liste „von außen nach innen“ ist im Abstand, bei der häufigsten und der seltensten Lösung und im Chi-Quadrat-Abstand (0,026 gegen 0,056) fairer als die zufällige Wahl.
- **„Zeile für Zeile“ liegt nahe am schiefen Rand** der gemischten Listen: Über 0,17 lagen 6, 5 und 7 von je 3 000. Sie steht nirgends für „die“ feste Regel.
- **Gleicher Abstand, andere Lösungen:** „Zeile für Zeile“ und „Spalte für Spalte“ haben beide 0,171; die zweite ist das Spiegelbild der ersten an der Diagonale. Zwischen den 3 000 gemischten Listen der ersten Stichprobe ändert sich die Häufigkeit **derselben** Lösung um bis zum 6,30-Fachen (Median über die 78 Lösungen: 4,14).

### Listenfamilien

Drei Stichproben zu je 3 000 Listen, alle 18 Ereignisse gemischt (Listen-Seeds 100000, 200000 und 300000 fortlaufend; jede dieser Listen lässt sich in der App über den Listen-Seed einstellen):

| Stichprobe | kleinster / Median / größter Abstand | Abstand kleiner als bei zufälliger Wahl |
|---|---|---:|
| erste | 0,075 / 0,135 / 0,175 | 14 |
| zweite | 0,082 / 0,135 / 0,173 | 13 |
| dritte | 0,085 / 0,135 / 0,175 | 16 |

„Knotenweise“ heißt: beide Ereignisse einer Kreuzung nacheinander.

| Familie | Listen | kleinster / Median / größter | Abstand kleiner als bei zufälliger Wahl |
|---|---:|---|---:|
| Ecken, Randmitten, Mitte (von außen nach innen), Senke vor Quelle | 576, alle | 0,065 / 0,067 / 0,067 | 576 |
| Randmitten, Ecken, Mitte | 576, alle | 0,101 / 0,105 / 0,107 | 0 |
| Mitte, Randmitten, Ecken (von innen nach außen) | 576, alle | 0,121 / 0,130 / 0,132 | 0 |
| knotenweise, Mitte zuletzt, die acht anderen beliebig | 40 320, alle | 0,065 / 0,109 / 0,158 | 7 552 (18,7 %) |
| knotenweise, Kreuzungen gemischt | 1 000, Stichprobe | 0,065 / 0,122 / 0,168 | 60 |

**„Die Mitte zuletzt“ allein reicht nicht:** Mit zeilenweisem Rest liegt der Abstand bei 0,155. Welche Eigenschaft einer Liste ihren Abstand bestimmt, ist hier nicht geklärt. Die Familie „von außen nach innen“ ist an **diesem** Netz gemessen.

**Blocklisten:** Bei „alle Senken vor allen Quellen“ ist die Reihenfolge innerhalb der Blöcke egal: 200 gemischte Blocklisten geben dieselbe Verteilung (höchstens 10⁻⁹ auseinander), und auf denselben Würfeln liefern drei Listenpaare in je 10 000 Tabellen denselben Lauf (Ausgabe und Mehrfachmenge der Neuziehungen). Grund (eigene Überlegung): Die Senkenphase ist vertauschbar wie im extremalen Fall. Wird danach eine Quelle neu gewürfelt, kann nur dieselbe Kreuzung zur Senke werden.

### Leicht gestörte Listen

Mit Wahrscheinlichkeit ε je Schritt zufällige Wahl, sonst Liste (berechnet):

| Liste | ε = 0 | ε = 0,1 | ε = 0,25 | ε = 0,5 |
|---|---:|---:|---:|---:|
| Zeile für Zeile | 0,171 | 0,159 | 0,144 | 0,119 |
| erst alle Senken | 0,139 | 0,132 | 0,125 | 0,113 |
| von außen nach innen | 0,067 | 0,071 | 0,077 | 0,085 |
| gemischt, Listen-Seed 1 | 0,122 | 0,116 | 0,111 | 0,103 |
| gemischt, Listen-Seed 7 | 0,096 | 0,094 | 0,093 | 0,094 |

Die ausgesuchte Liste bleibt bei den geprüften ε bis 0,5 im Abstand unter der zufälligen Wahl (0,096). Bei der Liste mit Listen-Seed 7, deren Abstand schon allein knapp darunter liegt (0,0957 gegen 0,0962), sinkt er mit etwas Zufall noch (geprüft bis ε = 0,25; bei 0,5 steigt er wieder). **Die Liste vor jeder Ziehung neu mischen** (dann für den Lauf fest) ergibt, gemittelt über die erste Stichprobe, Abstand 0,0935 (die zwei Hälften der Stichprobe: 0,0936 und 0,0934), also etwas unter der zufälligen Wahl in jedem Schritt (0,0962). Das ist ein anderes Verfahren. Diese Zahl steht nur hier, nicht in der App.

### Dieselben Würfel, andere Regel

10 000 Neuziehtabellen, Vergleich mit „Zeile für Zeile“ vorwärts, beide Verbote:

| andere Regel | andere Lösung | andere Mehrfachmenge neu gezogener Ereignisse |
|---|---:|---:|
| Zeile für Zeile rückwärts | 62,0 % | 76,2 % |
| gemischte Liste, Listen-Seed 1 | 46,0 % | 61,2 % |
| gemischte Liste, Listen-Seed 7 | 41,4 % | 52,5 % |
| zufällige Wahl (Zufalls-Seed 1) | 44,2 % | 61,2 % |

Standardfehler höchstens 0,5 Prozentpunkte. Mit nur der Ausfahrt-Bedingung in allen vier Fällen 0,0 % bei beidem. „Rückwärts“ ist bei „Zeile für Zeile“ das Spiegelbild von vorwärts (Netz um 180° gedreht, alle Pfeile umgedreht) und gleich weit von fair. Verteilung und Einzellauf sind zwei Dinge.

### Wer wird bevorzugt?

Mit beiden Verboten zerfallen die 78 Lösungen unter Drehen, Spiegeln und „alle Pfeile umdrehen“ in 9 Gruppen (2, 4, 8, 8, 8, 8, 8, 16, 16 Lösungen); mit nur der Ausfahrt-Bedingung die 352 Lösungen unter Drehen und Spiegeln in 50. Bei zufälliger Wahl ist jede Gruppe in sich gleich häufig; das folgt aus der Symmetrie. Die Blocklisten sind unter Drehen und Spiegeln gleich, beim Umdrehen der Pfeile nicht. Die übrigen in den Tests geprüften Listen teilen Gruppen auf, „Zeile für Zeile“ mit Spannen bis zum 1,36-Fachen der fairen Häufigkeit. Warum welche Gruppe vorn liegt, ist nicht erklärt.

### Die Stichprobe allein täuscht

| Ziehungen | faire Ziehung: Abstand der Stichprobe im Mittel | zufällige Wahl | Zeile für Zeile |
|---:|---:|---:|---:|
| 200 | 0,252 | 0,267 | 0,302 |
| 780 | 0,124 | 0,155 | 0,214 |
| 7 800 | 0,040 | 0,103 | 0,178 |

78 Lösungen; die Werte für die zufällige Wahl (wahr 0,096) und die Zeilenliste (wahr 0,171) sind Mittel aus 20 000 Stichproben aus der berechneten Verteilung. Bei 780 Ziehungen, zehn je Lösung, zeigt eine **faire** Ziehung im Mittel 0,124, mehr als die wahre Schiefe der zufälligen Wahl. Nach Häufigkeit sortiert sähe sie wie eine Treppe aus: häufigste durch seltenste Lösung im Median 5,67 bei 780 und 1,62 bei 7 800 Ziehungen (20 000 Wiederholungen). Die App sortiert deshalb nie so.

- **Punktweises 99-%-Band:** Bei fairer Ziehung liegen bei 7 800 Ziehungen im Mittel 0,68 gezogene Häufigkeiten (in der Abbildung die Punkte) außerhalb, in 50 % der Stichproben mindestens eine. Ein Punkt außerhalb ist also kein Befund.
- **Fehlalarm des Tests bei fairer Ziehung** (je 20 000 Wiederholungen): 78 Lösungen 1,0 bis 1,1 %, 352 Lösungen 1,0 bis 1,4 % (das Maximum bei 200 Ziehungen).
- **200 Ziehungen:** Der Test sieht die Schiefe nachgespielt in 8,9 % (zufällige Wahl), 59,6 % („Zeile für Zeile“) und 3,5 % („von außen nach innen“) der Stichproben. Die Näherung, die die App anzeigt, nennt 8,0 %, 60,1 % und 3,0 %.
- **Bei der nötigen Ziehungszahl** trifft der Test nachgespielt in 79 bis 81 % der Stichproben (vier Regeln).

### Kontrolle jenseits des Netzes: 3-SAT

12 Variablen, je 40 zufällige Formeln mit mindestens 2 Lösungen, je 200 gemischte Listen; Abstände gemittelt über die Formeln. Keine der 120 Formeln ist extremal.

| | 12 Klauseln | 24 Klauseln | 36 Klauseln |
|---|---:|---:|---:|
| Lösungen (Median) | 840 | 164,5 | 27,5 |
| zufällige Wahl | 0,075 | 0,148 | 0,170 |
| je Formel kleinste / mittlere (Median) / größte Liste | 0,065 / 0,097 / 0,125 | 0,119 / 0,193 / 0,264 | 0,112 / 0,239 / 0,396 |
| mittlere Liste minus zufällige Wahl (gepaart, Standardfehler) | +0,022 ± 0,001 | +0,044 ± 0,003 | +0,069 ± 0,005 |
| Formeln, deren mittlere Liste schiefer ist als die zufällige Wahl | 40 von 40 | 40 von 40 | 40 von 40 |
| Paare aus Formel und Liste, in denen die Liste fairer ist | 430 von 8 000 | 634 von 8 000 | 903 von 8 000 |
| Formeln mit mindestens einer faireren unter 200 Listen | 32 von 40 | 38 von 40 | 36 von 40 |
| Liste je Ziehung neu gemischt minus zufällige Wahl | −0,0016 ± 0,0002 | −0,0046 ± 0,0009 | −0,0042 ± 0,0015 |
| dieselbe Lösung zwischen 200 Listen, größtes Verhältnis (Median der Formeln) | 3,4 | 11,3 | 24,6 |
| gierige Regel (nächste Variable zufällig) minus zufällige Wahl | +0,071 ± 0,003 | −0,001 ± 0,007 | −0,048 ± 0,008 |
| gierige Regel (nächste Variable zufällig) fairer als die zufällige Wahl | 0 von 40 | 18 von 40 | 32 von 40 |

Bei 24 Klauseln ist diese gierige Regel im Mittel von der zufälligen Wahl nicht trennbar (Abstand unter 2 Standardfehlern); feste Variablenfolgen sind bei 3-SAT nicht gemessen. Die Bedingung des Lokalitätslemmas ist für diese Formeln nicht geprüft.

### Die einfachen Alternativen

- **Aufzählen und alles neu würfeln** sind hier exakt fair. Gezogene Richtungen je Lösung: 630,2 gegen 31,20 mit beiden Verboten (Faktor 20), 139,6 gegen 23,27 mit einem (Faktor 6). Mit nur der Ausfahrt-Bedingung ist dabei auch das Neuziehen exakt fair. Gezählt sind nur Würfe von Richtungen, weder das Prüfen noch der Zufall für die Auswahl.
- **Gierige Regel** (eine Straße nach der anderen mit einer noch erlaubten Richtung, bei Sackgasse Neustart), über alle Teilbelegungen gerechnet. Hier kommt es auf die Reihenfolge der Straßen an:

| gierige Regel | beide Verbote | nur Ausfahrt | Erfolg je Versuch (beide / nur Ausfahrt) |
|---|---:|---:|---|
| nächste Straße zufällig | 0,072 | 0,080 | 0,592 / 0,651 |
| Straßen nach Nummer, eine feste Folge (vorwärts wie rückwärts) | 0,282 | 0,306 | 0,844 / 0,681 |

Die Nummernfolge ist nur eine von vielen. In 3 000 zufällig gezogenen festen Straßenfolgen lag ihr Abstand mit beiden Verboten zwischen 0,099 und 0,310 (Median 0,188), mit nur der Ausfahrt-Bedingung zwischen 0,195 und 0,409 (Median 0,263); alle 3 000 lagen mit beiden Verboten über der zufälligen Wahl (0,096), 382 von ihnen nicht über der schiefsten Liste der Stichproben (0,175). Mit zufälliger nächster Straße ist die gierige Regel mit beiden Verboten im Abstand fairer als das Neuziehen mit zufälliger Wahl. Mit nur der Ausfahrt-Bedingung ist das Neuziehen exakt fair, die gierige Regel in keiner dieser Folgen und auch nicht mit zufälliger Straße.

### Gilt hier die Bedingung des Lemmas? Die übliche nicht

Das Lokalitätslemma sagt unter seiner Bedingung, dass es eine Lösung gibt; die Schranke für die mittlere Zahl der Neuziehungen stammt von Moser und Tardos. Nachgerechnet (`tests/test_lemma.py`): Die übliche unsymmetrische Form hat auf beiden Netzen keine zulässigen Hilfszahlen, weder auf dem Abhängigkeitsgraphen (gemeinsame Straße) noch auf dem Konfliktgraphen (gemeinsame Straße mit widersprechenden Werten). Die symmetrische Form ist weit verletzt (e · p · (d + 1) = 3,40 bzw. 6,80). Shearers Bedingung (alle 2⁹ bzw. 2¹⁸ Teilmengen) ist mit nur der Ausfahrt-Bedingung erfüllt und mit beiden Verboten verletzt. Dass das Neuziehen hier trotzdem endet, zeigt die Rechnung selbst.

### „Ausfahrt und Einfahrt“ und „überall hinkommen“

Auf 2 × 3 und 3 × 3 Kreuzungen sind alle Lösungen stark zusammenhängend (6 von 6, 78 von 78), auf 3 × 4 nur 1 014 von 1 214.

## Zahl und Test

| Zahl | Test (`tests/…`) | Art |
|---|---|---|
| Handbeispiel mit drei Schaltern (1/6, 7/36, 2/9; Abstände 1/15, 2/45) | `test_chain.py` | Bruch gegen Rechnung |
| 352 und 78 Lösungen, 24 Paare, 9 und 50 Gruppen | `test_oracle_welche_loesung.py`, `test_chain.py`, `test_symmetry.py` | exakt |
| 4,548 = 1601/352, 23,27 | `test_oracle_welche_loesung.py`, `test_claims.py` | Rechnung, Band |
| Regeltabelle | `test_claims.py`, `test_frozen.py` | berechnet |
| Listenstichproben | `test_claims.py` gegen die Datei; `test_frozen.py` rechnet 40 der ersten 3 000 neu | Datei und Stichprobe; vollständig mit `--check` |
| Listenfamilien | `test_frozen.py` (drei Familien zu 576 neu; Mitte zuletzt: Vertreter und Datei) | neu bzw. Datei |
| Blocklisten | `test_table.py` (2 Paare, 300 Tabellen neu), `test_claims.py` (Datei) | Stichprobe und Datei |
| Tauschsuche | `test_frozen.py` (gefundene Listen neu gerechnet, lokal nicht verbesserbar) | neu; die Suche selbst nur mit `--check` |
| Gestörte Listen, Würfeltabellen, gierige Regel | `test_frozen.py` (vollständig neu) | neu, Band |
| Feste Straßenfolgen | `test_claims.py` (Datei), `test_frozen.py` (Stichprobe samt kleinstem und größtem Wert neu) | Datei und Stichprobe; vollständig mit `--check` |
| Listen mit kleinerem Abstand in den anderen Maßen (43, 40, 6) | `test_claims.py` (Datei), `test_frozen.py` (erste Stichprobe neu) | Datei und Stichprobe; vollständig mit `--check` |
| 3-SAT | `test_frozen.py` (je Dichte die erste Formel neu), `test_claims.py` (Zusammenfassung aus der Datei) | Stichprobe und Datei |
| Stichproben-Abstand, Band, Fehlalarm | `test_oracle_statistik.py`, `test_frozen.py` (3 Zellen neu), `test_claims.py` | Rechnung, Datei |
| Trefferchance | `test_claims.py` (Datei), `test_frozen.py` (Näherung gegen Nachspielen) | Datei, Band |
| Lemma-Bedingung | `test_lemma.py` | neu |
| Zusammenhang | `test_oracle_welche_loesung.py` | neu mit networkx |

Rechenzeiten sind Richtwerte und nicht im Test.

## Ehrliche Grenzen

- **Ein Netz mit 12 Straßen.** Größere Netze und andere Netzformen sind nicht gemessen; die 3-SAT-Kontrolle hat 12 Variablen.
- **Als Ziehverfahren wird das Neuziehen hier nicht gebraucht:** Bei 4 096 Zuständen sind Aufzählen und alles neu würfeln sofort da und exakt fair. Wo beides nicht mehr geht, ist hier nicht nachgerechnet.
- **Extremal ist hinreichend, nicht notwendig:** Auf einem Ring aus vier Straßen mit beiden Verboten ist die Instanz nicht extremal und die zufällige Wahl trotzdem exakt fair (zwei Lösungen, Symmetrie).
- Regeln mit Gedächtnis sind im nicht extremalen Fall nicht auf Verzerrung gemessen.
- Alle Verteilungen sind Gleitkommarechnungen (Brüche nur im Handbeispiel und auf 2 × 3).
- Die nötige Ziehungszahl ist eine Näherung und setzt voraus, dass man alle Lösungen kennt.
- Die Rechenzeit auf Streamlit Cloud ist nicht gemessen.

## Befunde und Korrekturen

Vor dem Bau lagen Erwartungswerte aus Messungen mit anderem Code und anderem Zufall vor; sie liegen nicht in diesem Repo, nachrechnen lässt sich die Spalte „gemessen“. Alle Zahlen dieser README sind mit dem Zufallsgenerator der Demo (SplitMix64) und neuen Seeds gemessen. Berechnete Verteilungen kamen unverändert heraus. Verschoben haben sich:

| Größe | Erwartung | gemessen |
|---|---|---|
| Spanne der ersten Listenstichprobe (Median) | 0,085 bis 0,177 (0,134) | 0,075 bis 0,175 (0,135) |
| fairer als die zufällige Wahl, drei Stichproben | 10, 15, 20 | 14, 13, 16 |
| Listen der ersten Stichprobe über 0,17 | 10 | 6 |
| dieselbe Lösung zwischen den Listen (größtes / Median) | 6,25 / 4,15 | 6,30 / 4,14 |
| knotenweise gemischt (1 000): fairer als zufällige Wahl, über 0,17 | 46, 1 | 60, 0 |
| schiefste gefundene Liste (nötige Ziehungen) | 0,184 (237) | 0,185 (245) |
| neu gemischte Liste je Ziehung | 0,0933 | 0,0935 |
| andere Lösung: rückwärts / gemischt Seed 7 / zufällige Wahl | 62,1 / 49,6 / 43,5 % | 62,0 / 41,4 / 44,2 % |
| 3-SAT, mittlere Liste (12 / 24 / 36 Klauseln) | 0,095 / 0,190 / 0,243 | 0,097 / 0,193 / 0,239 |
| 3-SAT, fairere Paare | 349 / 572 / 852 | 430 / 634 / 903 |
| 3-SAT, gierig minus zufällige Wahl bei 36 Klauseln | −0,066 | −0,048 |
| 3-SAT, gierige Regel fairer (12 / 24 / 36) | 0 / 19 / 36 von 40 | 0 / 18 / 32 von 40 |

Aussagen, die sich so nicht gehalten haben:

- **„Die gierige Regel ist hier fairer als die zufällige Wahl“** gilt mit zufällig gewählter nächster Straße. Mit den Straßen in der Reihenfolge ihrer Nummern liegt sie bei 0,282 statt 0,072. Die App zeigt beide Zeilen.
- **„Eine gemischte Liste“** als Beispiel hängt an der Liste: Mit dem Zufall der Demo ist die Liste zum Listen-Seed 7 zufällig eine der seltenen mit kleinerem Abstand als die zufällige Wahl. Die App zeigt deshalb Listen-Seed 1 und 7.
- **Neu gemischte Liste bei 3-SAT, 36 Klauseln:** erwartet war, dass sie von der zufälligen Wahl nicht trennbar ist. Gemessen liegt sie 0,0042 darunter bei Standardfehler 0,0015, also knapp über 2 Standardfehlern.
- **Trefferchance bei 200 Ziehungen:** Die angezeigte Näherung (8,0 % für die zufällige Wahl) liegt unter dem Nachgespielten (8,9 %).

## Tests

354 Tests. Arten: Einheiten an Handwerten (Kette, Netz, Würfeltabelle, Stichprobe, Zufall), Orakel auf anderem Rechenweg (`test_oracle_*.py`: Simulation in reinem Python mit selbst gebauten Ereignissen, scipy, Brüche, networkx, 300 zufällige extremale Formeln auch mit einer Regel mit Gedächtnis), Eigenschaften unter Umbenennen und Spiegeln, Verdikte an gesetzten Werten und über das Reglerraster, eingefrorene Daten, Claims, App mit AppTest, Layout, PDF, Footer, Laufzeit-Importe. Laufzeit lokal rund 80 bis 90 Sekunden mit `-n 2` (Richtwert).

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-App: Hauptbild (Experiment 1), drei weitere Experimente, Kernfragen, Grenzen, Formeln |
| `wlo_instance.py` | Netz, schlechte Ereignisse, benannte Listen als Folgen |
| `wlo_chain.py` | berechnete Ausgabeverteilung über alle Zustände |
| `wlo_sample.py` | Stichprobe aus echten Läufen, alles neu würfeln |
| `wlo_table.py` | Neuziehtabelle, Lauf Schritt für Schritt |
| `wlo_symmetry.py` | Drehen, Spiegeln, Pfeile umdrehen, Gruppen |
| `wlo_stats.py` | Abstand, Test, nötige Ziehungen, Rauschband (ohne scipy) |
| `wlo_greedy.py`, `wlo_sat.py` | gierige Vergleichsregel und 3-SAT-Formeln (für die vorab gerechneten Zahlen) |
| `wlo_evaluation.py` | Kennzahlen, Verdikte, Tabellen und Texte |
| `wlo_frozen.py`, `wlo_frozen.json` | vorab gerechnete Messreihen |
| `tools/wlo_make_frozen.py` | erzeugt und prüft `wlo_frozen.json` |
| `wlo_rng.py`, `wlo_vecrng.py` | SplitMix64 (Kopie der Vorlage) und vektorisierte Fassung |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `wlo_constants.py`, `wlo_presets.py`, `wlo_layout.py` | Auswahlmöglichkeiten, Presets und Permalink, fester Kopf |
| `wlo_visualization.py`, `wlo_pdf_export.py` | Abbildungen (Achsen gesperrt), PDF-Bericht |
| `tests/` | Testsuite |

## Bewusst nicht enthalten

Zufallslauf und WalkSAT, das allgemeine exakte Verfahren von Guo, Jerrum und Liu, paralleles Neuziehen als Regler, die je Ziehung neu gemischte Liste in der App, größere Netze und Netzwahl, 3-SAT als wählbare Familie, Laufzeit-Skalierung, eine Erklärung, welche Listeneigenschaft den Abstand bestimmt, Anklicken der Balken (die Lösung wird über ein Auswahlfeld gewählt) und eine Logistik-Kulisse. Nach Guo, Jerrum und Liu (Einleitung) fällt auch Wilsons Verfahren für zufällige Spannbäume in denselben Rahmen; es hat hier keinen eigenen Abschnitt.

## Quellen

| Quelle | Wofür | Gelesen |
|---|---|---|
| Heng Guo, Mark Jerrum, Jingcheng Liu: Uniform Sampling Through the Lovász Local Lemma, arXiv:1611.01647v4 | Algorithmus 1, Bedingung 5, Sätze 8 und 13, §4.1 mit Algorithmus 3 und Satz 15, Aussagen der Einleitung | genannte Stellen: Textauszug der v4 und eine HTML-Fassung (ar5iv); nicht der ganze Aufsatz |
| Moser, Tardos (Neuziehverfahren) | Verfahren und Schranke für die mittlere Zahl der Neuziehungen | nicht gelesen, zitiert nach Guo u. a. |
| Cohn, Pemantle, Propp (Sink-Popping) | Name des extremalen Falls | nicht gelesen, zitiert nach Guo u. a. |

Eine Neuheit wird nicht behauptet.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Vorgesehen ist Python 3.14 auf Streamlit Cloud; die Tests laufen in der CI mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, NumPy, pandas, Plotly und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
