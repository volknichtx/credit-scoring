# Credit Scoring · Projekt 04 Kreditwürdigkeitsprüfung

Banken und Fintechs nutzen Scoring-Modelle für Kreditentscheidungen. In diesem Hochschulprojekt trainieren wir Modelle, die Kreditverträge mit späteren Problemen erkennen sollen. Wir bewerten sie nach Vorhersagegüte, Fairness und Transparenz.

## Kurzfassung

- **Umgesetzt** sind die explorative Datenanalyse (EDA), das Preprocessing, das Training von fünf Verfahren und ihr vollständiger interner Vergleich. Daraus sind eine Vorauswahl von drei Kandidaten und ein Validierungsplan entstanden.
- **Zentrales Ergebnis.** Die beste Trennschärfe und die geringsten Fehlerkosten entfallen auf verschiedene Modelle. Der Random Forest sortiert die Verträge im Mittel am besten. Bei der festen Entscheidungsschwelle 0,5 verursacht er aber die höchsten Kosten aller lernenden Verfahren.
- **Einordnung.** Alle Werte stammen aus interner Validierung auf 800 Trainingsfällen. Die 200 Testfälle sind zurückgehalten, Testergebnisse liegen noch nicht vor. Modell, Merkmalsvariante und Schwelle sind weiterhin offen.

**Inhalt:** [Projektziel und Daten](#projektziel-und-daten) · [Aufbau des Projekts](#aufbau-des-projekts) · [Lokale Ausführung](#lokale-ausführung) · [Erkenntnisse der EDA](#erkenntnisse-der-eda) · [Preprocessing](#preprocessing) · [Modellierung](#modellierung) · [Ergebnisse](#ergebnisse-der-internen-validierung) · [Status und Ausblick](#status-und-ausblick) · [Quellen](#quellen-und-lizenz)

## Projektziel und Daten

Wir untersuchen drei Fragen.

1. Wie gut lassen sich bei bereits bewilligten Krediten Verträge mit späteren Problemen erkennen?
2. Wie verändern sich die Ergebnisse, wenn wir Alter, Familienstand und Geschlecht sowie die historische Einstufung als ausländische Arbeitskraft gemeinsam herausnehmen?
3. Wie lassen sich Fehlentscheidungen und das Verhalten der Modelle nachvollziehen?

Grundlage ist [`data/german.data`](data/german.data), die kategorial codierte Originaldatei des UCI-Datensatzes [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77). Sie enthält 1.000 Fälle mit 20 Eingangsmerkmalen und der Zielvariable `credit_risk`.

| Bedeutung | Originalcode | Modellcode | Rolle |
|---|---:|---:|---|
| Vertrag wie vereinbart erfüllt | 1 | 0 | Negative Klasse |
| Vertrag nicht wie vereinbart erfüllt | 2 | 1 | Positive Klasse, soll erkannt werden |

**Was die Daten nicht hergeben.** Die Stichprobe umfasst nur bewilligte Kredite einer süddeutschen Bank aus den Jahren 1973 bis 1975. Problemfälle wurden gezielt überrepräsentiert ([Grömping, 2019](https://www1.bht-berlin.de/FB_II/reports/Report-2019-004.pdf)). Ihr Anteil von 30 % ist deshalb keine allgemeine Ausfallquote. Weil abgelehnte Anträge fehlen, lassen sich auch Bewilligungsquoten oder eine faire Vergabepraxis nicht rekonstruieren.

Das Projekt ist eine wissenschaftliche Untersuchung. Die Scores sind weder als Ausfallwahrscheinlichkeiten noch für automatische Kreditentscheidungen validiert.

## Aufbau des Projekts

| Notebook | Leitfrage | Beitrag zum Projekt |
|---|---|---|
| [`exploratory_data_analysis.ipynb`](notebooks/exploratory_data_analysis.ipynb) | Welche Datenqualität, Verteilungen, Zusammenhänge und Gruppenunterschiede liegen vor? | Begründet die Behandlung der Merkmale, die Altersgruppen und die Grenzen der Auswertung |
| [`data_preprocessing.ipynb`](notebooks/data_preprocessing.ipynb) | Wie werden aus Rohdaten vergleichbare Modelleingaben? | Legt Aufteilung, Zielkodierung, zwei Merkmalsvarianten und gemeinsame Folds fest und prüft sie |
| [`model_training.ipynb`](notebooks/model_training.ipynb) | Wie schneiden verschiedene Verfahren unter gleichen Bedingungen ab? | Trainiert die Pipelines, vergleicht ihre Vorhersagen, begründet die Vorauswahl und plant die Optimierung |

Inhaltlich bauen die Notebooks aufeinander auf. Technisch läuft jedes für sich, denn die Modellierung erzeugt alle nötigen Vorbereitungsschritte aus den Rohdaten neu. Vorhersagen und angepasste Modelle entstehen nur im Arbeitsspeicher und werden bisher nicht exportiert. Gespeichert sind die Ausgaben und Abbildungen in den Notebooks.

**Logischer Datenfluss.** Gestrichelte Verbindungen zeigen den geplanten Abschluss.

```mermaid
flowchart TD
    D["german.data · 1.000 Fälle"] --> S["Schemaprüfung und stratifizierte Aufteilung"]
    S --> T["800 Trainingsfälle"]
    S --> H["200 Testfälle · zurückgehalten"]
    T --> E["EDA · Merkmale und Gruppen"]
    E --> A["Variante A mit, Variante B ohne Gruppenmerkmale"]
    T --> K["5 gemeinsame Folds · je 640 / 160 Fälle"]
    A --> P["Je Fold eine neue Pipeline"]
    K --> P
    P --> F["640 Fälle · Transformation und Modell anpassen"]
    F --> V["160 Fälle · transformieren und vorhersagen"]
    V --> O["8.000 Vorhersagen zu 800 Verträgen"]
    O --> M["Interner Modellvergleich"]
    M --> C["Vorauswahl · drei Kandidaten"]
    C -.-> N["Optimierung mit verschachtelter Kreuzvalidierung · geplant"]
    T -.-> N
    N -.-> Z["Einmalige Abschlussevaluation · geplant"]
    H -.-> Z
```

## Lokale Ausführung

**Umgebung einrichten.** Wir verwenden Python 3.15.0. Die exakten Versionen der direkt benötigten Pakete stehen in [`requirements.txt`](requirements.txt). Unter macOS und Linux richten diese Befehle im Projektstamm die Umgebung ein.

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

In der Windows PowerShell ersetzen `py -3.15 -m venv .venv` und `.venv\Scripts\Activate.ps1` die ersten beiden Befehle.

| Paket | Aufgabe |
|---|---|
| NumPy | Numerische Berechnungen |
| pandas | Tabellen, Import und Auswertung |
| SciPy | Chi-Quadrat-Statistik in der EDA |
| scikit-learn | Aufteilung, Vorverarbeitung, Modelle und Kennzahlen |
| Matplotlib | Abbildungen |
| IPython | Darstellung von Tabellen und Texten in den Notebooks |
| ipykernel | Ausführung der Notebooks, etwa in VS Code mit Jupyter-Erweiterung |

Die festgelegten Versionen beschreiben unseren Ausführungsstand und keine Mindestanforderungen. Pakete, die pip als deren Abhängigkeiten mitinstalliert, sind nicht festgeschrieben.

**Notebooks ausführen**

1. `german.data` und `german.data-numeric` müssen im Ordner `data/` liegen. Die numerische Fassung liest nur die EDA zum Vergleich ein.
2. Das Notebook öffnen und den Kernel aus `.venv` wählen.
3. `notebooks/` als Arbeitsverzeichnis verwenden. Die EDA benötigt es zwingend, weil sie `../data/` anspricht. Die beiden anderen Notebooks laufen auch vom Projektstamm aus.
4. „Restart Kernel and Run All“ ausführen. Als Lesereihenfolge empfehlen wir EDA, Preprocessing und Modellierung.

| Meldung | Wahrscheinliche Ursache |
|---|---|
| `FileNotFoundError` | Datei fehlt oder das Arbeitsverzeichnis des Kernels ist falsch |
| `ModuleNotFoundError` | Falscher Kernel oder unvollständige Installation |
| „Datenstand weicht von der EDA ab“ | Inhalt oder Zeilenreihenfolge von `german.data` wurde verändert |
| „Trainingsindizes weichen ab“ | Daten, Einstellungen der Aufteilung oder Bibliotheksversion unterscheiden sich |

**Reproduzierbarkeit.** Wir verwenden den Zufallsstart 42 und für alle Modelle dieselben Folds. Preprocessing und Modellierung prüfen außerdem Rohdaten und Trainingsindex anhand von Prüfsummen.

Den Neuaufbau aus `requirements.txt` haben wir am 29.12.2026 unter macOS auf Apple Silicon mit Python 3.15.0 getestet. Alle drei Notebooks liefen in der neuen Umgebung fehlerfrei durch. Tabellen und Abbildungen stimmten mit den gespeicherten Ausgaben überein, die 8.000 Vorhersagen mit denen der Projektumgebung. Linux und Windows haben wir nicht getestet. Mit anderen Paketversionen haben wir einzelne abweichende Vorhersagen beobachtet. Die Ursache ist nicht eingegrenzt, identische Ergebnisse in jeder Umgebung sind daher nicht zugesichert.

## Erkenntnisse der EDA

Die formalen Prüfungen umfassen alle 1.000 Fälle. Alle folgenden Auswertungen beruhen nur auf den 800 Trainingsfällen.

### Datenqualität und Klassenverteilung

- **Klassen.** Im Training stehen 560 unproblematische 240 problematischen Verträgen gegenüber. Wer immer die Mehrheitsklasse vorhersagt, erreicht 70 % Accuracy und erkennt kein einziges Problem. Deshalb verwenden wir mehrere Kennzahlen.
- **Codes.** Die Originaldokumentation ordnet mehreren Codes falsche Bedeutungen zu. Wir verwenden die Korrekturen nach Grömping (2019). Technisch fehlende Werte gibt es nicht. Davon zu unterscheiden sind zulässige, aber unbeobachtete Kategorien wie A47 und mehrdeutige Kategorien wie A61, die „unbekannt“ und „kein Sparkonto“ zusammenfasst.
- **Auffällige Werte.** Die 1,5-IQR-Regel vergleicht Werte mit dem Abstand der mittleren 50 % (Interquartilsabstand). Sie markiert 50 Laufzeiten, 58 Beträge und 25 Alterswerte, zusammen 133 Markierungen in 115 Fällen. Das belegt keine Eingabefehler. Wir behalten alle Fälle.

### Zusammenhänge

Wir haben alle 190 Paare der 20 Eingangsmerkmale untersucht. Pearson misst lineare Zusammenhänge metrischer Merkmale, Spearman monotone Zusammenhänge geordneter Merkmale und der korrigierte Kontingenzkoeffizient Zusammenhänge zwischen Kategorien. Die Beträge der drei Maße sind nicht direkt vergleichbar.

| Befund | Wert | Bedeutung |
|---|---|---|
| Laufzeit und Betrag | Pearson 0,638, Spearman 0,622 | Höhere Beträge gehen mit längeren Laufzeiten einher. Ohne 17 gemeinsam auffällige Fälle bleibt Pearson bei 0,564. |
| Wohnsituation und Vermögensart | Kontingenz 0,760 | Die Angaben überschneiden sich deutlich, aber nicht vollständig. |
| Girokontostatus und Zielvariable | Kontingenz 0,453 | Dies ist der stärkste einzelne Zusammenhang mit dem Ziel. |

Ohne Girokonto bei der kreditgebenden Bank (A11) gehören 47,9 % der Verträge zur Problemklasse. Bei einem Saldo ab 200 DM oder einem mindestens einjährigen Gehaltskonto (A14) sind es 12,0 %. Das belegt weder eine Ursache noch eine Rangfolge der Modellmerkmale. Wegen einer paarweisen Korrelation allein haben wir kein Merkmal entfernt.

### Explorative Fairnessanalyse

- **Alter.** Der Anteil der Problemklasse beträgt 35,9 % bis 27 Jahre, 31,0 % über 27 bis 33, 23,9 % über 33 bis 41 und 27,9 % über 41 Jahre. Er sinkt also nicht durchgehend.
- **Familienstand und Geschlecht.** `personal_status_sex` vermischt beide Angaben. Bei A92 mit 249 von 800 Fällen ist das Geschlecht nicht eindeutig bestimmbar. Wir werten deshalb nur die kombinierten Kategorien aus.
- **Historische Einstufung als ausländische Arbeitskraft.** Der Anteil liegt bei 30,8 % in A201 („Nein“) und 9,7 % in A202 („Ja“). In A202 sind nur 3 von 31 Fällen problematisch. Ein einziger weiterer übersehener Fall verändert die Falsch-Negativ-Rate dort um 33,3 Prozentpunkte. Fehlen problematische Fälle ganz, ist die Rate nicht bestimmbar.
- **Mögliche Stellvertretermerkmale.** Die Altersgruppe hängt mit Beschäftigungsdauer (0,439) und Wohnsituation (0,392) zusammen. Ein Modell könnte Altersinformationen also auch dann indirekt nutzen, wenn das Alter fehlt. Eine Diskriminierung ist damit nicht nachgewiesen.

Diese Zahlen beschreiben historische Verträge. Ob ein Modell einzelne Gruppen häufiger falsch einstuft, haben wir noch nicht untersucht.

## Preprocessing

**Wie machen wir die Modelle vergleichbar, ohne Informationen aus der Bewertung vorwegzunehmen?**

1. **Aufteilung.** `train_test_split` trennt 800 Trainings- und 200 Testfälle. Durch die Stratifizierung bleibt der Klassenanteil in beiden Teilen gleich.
2. **Ziel und Gruppen.** `y_train` behält die Originalcodes, `y_train_model` enthält die Modellcodes. `groups_train` bewahrt die drei Gruppenmerkmale und die Altersgruppen für spätere Auswertungen auf. Die Altersgruppe selbst ist kein Modellmerkmal.
3. **Metrische Merkmale.** `StandardScaler` bringt Laufzeit, Betrag und gegebenenfalls Alter auf eine gemeinsame Skala. Bei der regularisierten logistischen Regression hinge die Stärke der Bestrafung sonst von der Einheit ab. Baumverfahren brauchen diesen Schritt nicht, erhalten so aber dieselben Eingaben.
4. **Kategoriale Merkmale.** `OneHotEncoder` bildet für jede zulässige Ausprägung eine eigene Spalte. So unterstellen wir keine gleichen Abstände zwischen Codes. Die Kategorien stammen aus dem geprüften Codebuch. A47 ist zulässig, aber unbeobachtet, und erhält eine Spalte aus Nullen. Den unzulässigen Code A95 weist dagegen bereits die Schemaprüfung zurück. Der Encoder verarbeitet anschließend nur die Merkmale der jeweiligen Variante, in B also nicht `personal_status_sex`. Seltene Kategorien fassen wir nicht zusammen.
5. **Varianten.** `make_preprocessor` verbindet beide Schritte in einem `ColumnTransformer` und liefert unangepasste Vorlagen für zwei Varianten.
6. **Folds.** `StratifiedKFold` teilt die Trainingsfälle in fünf gleich große Teile. Jeder Teil dient einmal zur Validierung (160 Fälle, davon 48 problematisch), die übrigen vier zum Anpassen (640 Fälle, davon 192 problematisch).

| Variante | Ausgangsmerkmale | Standardisiert | Indikatorspalten | Eingabespalten |
|---|---:|---:|---:|---:|
| A mit Gruppenmerkmalen | 20 | 3 | 69 | 72 |
| B ohne Gruppenmerkmale | 17 | 2 | 63 | 65 |

Variante B lässt `age`, `personal_status_sex` und `foreign_worker` gemeinsam weg. Der Einfluss eines einzelnen dieser Merkmale lässt sich daraus nicht ableiten.

Mittelwert und Standardabweichung der Skalierung bestimmen wir in jedem Fold nur aus den 640 Anpassungsfällen. Sonst flössen Informationen aus den Validierungsfällen in das Modell ein. Dieses Data Leakage kann Ergebnisse zu gut erscheinen lassen.

## Modellierung

**Was geschieht in einem Fold?** `make_model_pipeline` verbindet frische Kopien von Vorverarbeitung und Klassifikator. `predict_folds` passt diese Pipeline an 640 Fälle an und berechnet für die übrigen 160 einen Score der Problemklasse. Ab einem Score von 0,5 gilt ein Vertrag als problematisch.

Nach fünf Folds hat jeder Vertrag eine Vorhersage von einem Modell, das ihn beim Anpassen nicht kannte. Solche Vorhersagen heißen Out-of-Fold (OOF). Fünf Verfahren, zwei Varianten und fünf Folds ergeben 50 Anpassungen und 8.000 Vorhersagezeilen. Das sind keine 8.000 unabhängigen Fälle, denn sie betreffen dieselben 800 Verträge.

Jede Zeile enthält sieben Felder. `row_id` und `fold` ordnen den Vertrag zu, `model` und `variant` das Verfahren. `y_true` ist die tatsächliche Klasse, `y_score` der Score und `y_pred` die Einstufung.

| Verfahren | Zentrale Einstellungen | Beitrag zum Vergleich |
|---|---|---|
| DummyClassifier | `strategy="prior"` | Referenz ohne Merkmale. Alle Verträge erhalten den Score 0,30 und gelten als unproblematisch. |
| Logistische Regression | L2, `C=1.0`, `solver="lbfgs"`, `max_iter=2000` | Lineares Modell auf der Log-Odds-Skala, vergleichsweise gut interpretierbar |
| Entscheidungsbaum | Gini, `max_depth=4`, `min_samples_leaf=10` | Nachvollziehbare Regeln, nichtlineare Zusammenhänge und Wechselwirkungen |
| Random Forest | 300 Bäume, Bootstrap, `max_features="sqrt"` | Mittelt die Schätzungen vieler unterschiedlicher Bäume |
| Gradient Boosting | Log-Loss, 100 Stufen, Lernrate 0,1, `max_depth=3` | Jeder neue Baum korrigiert die bisherige Vorhersage anhand des negativen Gradienten |

Die Einstellungen standen vor dem ersten Training fest. Die drei Baumverfahren verwenden den Zufallsstart 42. Eine Optimierung hat noch nicht stattgefunden.

**Übergabe an spätere Auswertungen.** Abschnitt 7.1 des Notebooks stellt fünf geprüfte Tabellen bereit. `oof_predictions` enthält die Vorhersagen, `fold_metrics` die Kennzahlen je Fold, `model_comparison` deren Zusammenfassung und `pooled_metrics` die Werte über alle 800 Verträge. `oof_with_groups` ordnet jeder Vorhersage über `row_id` die Gruppenmerkmale ihres Vertrags zu. Die Tabellen bestehen nur im laufenden Kernel. Nach einem Neustart müssen die Zellen erneut laufen.

## Ergebnisse der internen Validierung

**Kennzahlen.** `compute_metrics` berechnet alle Werte aus Klassen und Scores, `metrics_by` wendet dies je Fold oder über alle Fälle an, und `summarize_folds` bildet Mittelwert und Standardabweichung der Folds.

- **Rangfolge.** ROC-AUC (Fläche unter der Receiver-Operating-Characteristic-Kurve) misst, wie zuverlässig problematische Verträge höhere Scores erhalten als unproblematische. Ein Wert von 0,5 entspricht bei der mittleren Paarordnung einer zufälligen Rangfolge. Dass die gesamte Kurve auf der Diagonalen liegt, folgt daraus nicht. Der Mittelwert über fünf Folds ist unser primäres Vergleichsmaß. Average Precision fasst die Precision über verschiedene Schwellen zusammen und gewichtet sie mit dem jeweiligen Zuwachs des Recalls.
- **Einstufung bei 0,5.** Accuracy, Balanced Accuracy, Precision, Recall und F1 hängen von der Schwelle ab. Recall ist der Anteil erkannter Probleme, Precision der Anteil zutreffender Warnungen. Ohne jede Warnung ist die Precision nicht bestimmbar.
- **Güte der Scores.** Der Brier Score mittelt die quadrierten Abweichungen zwischen Score und Klasse. Ein kleinerer Wert allein belegt keine bessere Kalibrierung.
- **Kosten.** Wir rechnen mit C = 5 · FN + FP. FN sind übersehene Probleme, FP Fehlalarme. Die Gewichte stammen aus dem Statlog-Benchmark und sind keine Eurobeträge.

Jede Zelle zeigt Variante A / Variante B. Accuracy, Recall und ROC-AUC sind Mittelwerte der fünf Folds. Die Kosten sind über alle 800 OOF-Fälle summiert.

| Verfahren | Accuracy | Recall | ROC-AUC | Kosten |
|---|---:|---:|---:|---:|
| DummyClassifier | 70,0 / 70,0 % | 0,0 / 0,0 % | 0,500 / 0,500 | 1.200 / 1.200 |
| Logistische Regression | 73,9 / 74,4 % | 44,6 / 45,0 % | 0,770 / 0,764 | 741 / **733** |
| Entscheidungsbaum | 71,9 / 72,3 % | **47,1** / 45,0 % | 0,725 / 0,719 | **733** / 750 |
| Random Forest | 74,9 / **75,4 %** | 37,1 / 38,8 % | **0,789** / 0,778 | 805 / 785 |
| Gradient Boosting | 73,4 / 73,9 % | 40,4 / 42,1 % | 0,779 / 0,776 | 785 / 765 |

Fett markiert ist der jeweils günstigste Wert einer Spalte.

- **Gute Rangfolge, hohe Kosten.** Der Random Forest erreicht in beiden Varianten die höchste mittlere ROC-AUC und Average Precision. Bei 0,5 übersieht er aber 151 (A) und 147 (B) von 240 Problemen und verursacht die höchsten Kosten der lernenden Verfahren. Die ROC-AUC bewertet alle Schwellen gemeinsam, die Kosten nur eine einzige.
- **Gleiche Kosten, andere Fehler.** Logistische Regression B und Entscheidungsbaum A kosten je 733 Einheiten. Die Regression hat 132 FN und 73 FP, der Baum 127 FN und 98 FP. Fünf weniger übersehene Probleme gleichen 25 zusätzliche Fehlalarme genau aus. Dabei unterscheiden sich Verfahren und Variante zugleich.
- **Einfache Kostenreferenz.** Stuft man rechnerisch alle Verträge als problematisch ein, entstehen 560 Fehlalarme. Das kostet 560 Einheiten und damit weniger als jedes Modell bei 0,5. Diese Regel unterscheidet nicht zwischen Verträgen. Sie dient nur als Referenz und ist keine Empfehlung für reale Kreditentscheidungen. Sie zeigt, warum wir die Schwelle noch untersuchen müssen.
- **Geringe Streuung, begrenzte Kalibrierung.** Gradient Boosting hat unter den lernenden Verfahren die kleinste Standardabweichung der ROC-AUC zwischen den Folds (0,030 in A und 0,038 in B). In B liegt der Mittelwert mit 0,776 nahe an dem des Random Forest (0,778). Seine hohen Scores überschätzen jedoch den beobachteten Anteil. Im höchsten Intervall von Variante A beträgt der mittlere Score 0,876, tatsächlich problematisch sind 20 von 33 Verträgen.
- **Einfluss der Gruppenmerkmale.** Ohne sie wechselt die Einstufung bei 38 (logistische Regression), 13 (Entscheidungsbaum), 48 (Random Forest) und 50 (Gradient Boosting) von 800 Verträgen. Beim Boosting fallen 27 Fehler weg und 23 kommen hinzu. Ähnliche Gesamtwerte können also unterschiedliche Verträge betreffen und ersetzen keine Prüfung der Fehler nach Gruppen. Weder eine Diskriminierung noch die Wirkung eines einzelnen Merkmals lässt sich daraus ableiten.

**Grenzen.** Random Forest, Gradient Boosting und logistische Regression liegen bei der ROC-AUC je Variante höchstens 0,019 auseinander, bei Standardabweichungen zwischen den Folds von 0,030 bis 0,064. Außerdem überlappen sich die Trainingsanteile. Eine gesicherte Überlegenheit lässt sich daraus nicht ableiten.

**Vorauswahl.** Drei Verfahren untersuchen wir weiter.

- **Logistische Regression.** Sie ist vergleichsweise gut erklärbar und verursacht in Variante B mit 733 Einheiten die niedrigsten Kosten aller fünf Verfahren.
- **Random Forest.** Er sortiert die Verträge im Mittel am besten. Offen ist, ob eine andere Schwelle besser zu seinen Scores passt.
- **Gradient Boosting.** Es kostet bei 0,5 in beiden Varianten 20 Einheiten weniger als der Random Forest, und seine ROC-AUC schwankt unter den lernenden Verfahren am wenigsten.

Der einzelne Entscheidungsbaum bleibt nachvollziehbare Regelreferenz, der DummyClassifier die konstante Baseline.

## Status und Ausblick

Das Modellierungsnotebook ist abgeschlossen. Sein Kapitel 8 beantwortet die Forschungsfragen M1 bis M4 zu Trennschärfe, Fehlerkosten, Gruppenmerkmalen und geeigneten Kandidaten.

| Arbeitspaket | Status |
|---|---|
| EDA, Preprocessing, Training der fünf Verfahren | Umgesetzt |
| Vergleich von Kennzahlen, Konfusionsmatrizen und ROC-Kurven | Umgesetzt |
| Precision-Recall-Kurven, Kalibrierung, Streuung, Einfluss der Gruppenmerkmale im Gesamtvergleich | Umgesetzt |
| Vorauswahl der Kandidaten und Validierungsplan | Umgesetzt |
| Optimierung und Wahl der Schwelle mit verschachtelter Kreuzvalidierung | Geplant |
| Modellfairness, also Modellfehler nach Gruppen | Geplant |
| Erklärbarkeit der Vorhersagen | Geplant |
| Abschlussevaluation auf den 200 Testfällen | Geplant |

**Nächste Schritte**

1. **Kandidaten optimieren.** Welche Einstellungen verbessern die Trennschärfe, und welche Schwelle passt zu den Fehlerkosten? Hyperparameter, Klassengewichte und Samplingverfahren sind mögliche Experimente. In der verschachtelten Kreuzvalidierung wählt die innere Schleife aus. Die äußere bewertet diesen Auswahlprozess auf Fällen, die an der jeweiligen Auswahl nicht beteiligt waren. Gewichtung und Sampling bleiben auf die Trainingsanteile beschränkt. Weil die Vorauswahl bereits auf denselben 800 Verträgen beruht, ist auch das keine völlig unabhängige Bestätigung.
2. **Modellfairness prüfen.** Bisher liegt nur die explorative Gruppenanalyse der EDA vor. Unterscheiden sich Falsch-Positiv- und Falsch-Negativ-Raten zwischen den Gruppen? Wir nennen Zähler und Nenner, kennzeichnen nicht bestimmbare Raten und diskutieren die Folgen beider Fehlerarten getrennt.
3. **Entscheidungen erklären.** Welche Merkmale und Regeln prägen die Vorhersagen? Ausgangspunkt sind Koeffizienten und Baumregeln. Für komplexere Modelle kommen Verfahren wie SHAP infrage, umgesetzt ist davon noch nichts.
4. **Abschließend evaluieren.** Wie gut ist das vorab festgelegte Modell samt Schwelle auf neuen Fällen? Auf die 200 Testfälle greifen wir erst zu, wenn das gesamte Verfahren feststeht. Dann passen wir das Modell auf allen 800 Trainingsfällen an und bewerten es einmalig. Unsicherheit, Datengrenzen und Paketversionen dokumentieren wir.

## Quellen und Lizenz

**Daten**

- Hofmann, H. (1994). [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77). UCI Machine Learning Repository.
- Grömping, U. (2019). [South German Credit Data. Correcting a Widely Used Data Set](https://www1.bht-berlin.de/FB_II/reports/Report-2019-004.pdf). Bericht 04/2019, Beuth Hochschule für Technik Berlin.

**Methodik**

- Bengio, Y. und Grandvalet, Y. (2004). [No Unbiased Estimator of the Variance of K-Fold Cross-Validation](https://www.jmlr.org/papers/v5/grandvalet04a.html). Journal of Machine Learning Research, 5, 1089–1105.
- Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324). Machine Learning, 45(1), 5–32.
- Cawley, G. C. und Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). Journal of Machine Learning Research, 11, 2079–2107.
- Elkan, C. (2001). [The Foundations of Cost-Sensitive Learning](https://cseweb.ucsd.edu/~elkan/rescale.pdf). IJCAI’01.
- Fawcett, T. (2006). [An introduction to ROC analysis](https://doi.org/10.1016/j.patrec.2005.10.010). Pattern Recognition Letters, 27(8), 861–874.
- Friedman, J. H. (2001). [Greedy Function Approximation: A Gradient Boosting Machine](https://doi.org/10.1214/aos/1013203451). The Annals of Statistics, 29(5), 1189–1232.
- scikit-learn 1.9. [Vermeidung von Data Leakage](https://scikit-learn.org/1.9/common_pitfalls.html#data-leakage).

Die vollständigen Quellenverzeichnisse stehen am Ende der Notebooks.

**Lizenz.** Das Repository steht unter der [MIT-Lizenz](LICENSE). Für den Datensatz gelten die Angaben im UCI-Eintrag.
