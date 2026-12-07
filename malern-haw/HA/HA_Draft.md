# 1. Einleitung

Irgendwas über Klassifikation und Computer Vision sagen, dass Methoden sehr unterschiedlich sind, und selbst einfache Methoden können gute Ergebnisse zeigen.

# 2. Methoden und Material

## 2.1 Datensatz und explorative Analyse  
  
Verwendet wird Fashion-MNIST [1] : 70 000 Graustufenbilder (28 × 28 = 784 Pixel) von Zalando-Artikeln aus zehn Klassen (T-Shirt/Top, Hose, Pullover, Kleid, Mantel, Sandale, Hemd, Sneaker, Tasche, Stiefelette), vorab aufgeteilt in 60 000 Trainings- und 10 000 Testbilder.  
  
Die explorative Analyse (Notebook, Abschnitt 2.1) zeigt:  
  
- **Klassenverteilung:** Alle Klassen sind exakt gleich groß (6 000 Trainings- bzw. 1 000 Testbilder).  
- **Durchschnittsbilder (Abb. 1):** Schuhe, Hosen und Taschen haben klar unterscheidbare Silhouetten. T-Shirt/Top, Pullover, Mantel und Hemd sind sich dagegen sehr ähnlich und unterscheiden sich nur in Details wie Ärmeln oder Kragen; hier sind die meisten Verwechslungen zu erwarten.  
- **Pixelintensitäten:** Etwa 50 % aller Pixel sind schwarzer Hintergrund (Wert 0).  
  
Einzelne Pixel sind somit kaum aussagekräftig; die Klassen unterscheiden sich in lokalen Formmerkmalen.  
  
![Durchschnittsbild jeder Klasse im Trainingsdatensatz](figures/abb1_mittelbilder.png)

## 2.2 Datenaufbereitung und Aufteilung  
  
Die Prüfung der Rohdaten (Notebook, Abschnitt 2.2.1) ergab keine fehlenden oder ungültigen Werte (Pixel 0–255, Labels 0–9). Imputation oder Ausreißerentfernung sind nicht nötig; Extremwerte sind gültige Bildinhalte. Kategorial ist nur die Zielvariable.  
  
Die weitere Aufbereitung ist modellabhängig:  
  
- **Random Forest:** Jedes Bild wird zu einem Vektor mit 784 Merkmalen transformiert. Eine Skalierung entfällt, da Entscheidungsbäume nur Schwellwerte einzelner Merkmale vergleichen [3].  
- **CNN:** Die Bilder bleiben zweidimensional, damit die Pixelnachbarschaft nutzbar ist, und werden auf 0–1 skaliert, was die gradientenbasierte Optimierung stabilisiert [6].  
  
Die vorgegebene Trennung in Trainings- und Testdaten wurde beibehalten, um mit der Literatur vergleichbar zu bleiben [1]. Beim Random Forest erfolgt die Hyperparameterwahl nur auf den Trainingsdaten per Kreuzvalidierung (Abschnitt 2.4.3). Beim CNN wurde die Epochenzahl dagegen anhand der Testdaten gewählt (Abschnitt 2.5.3), sodass dessen Testergebnis leicht optimistisch ist (Abschnitt 4.2).  

## 2.3 Qualitätsmaße  
  
Primäres Qualitätsmaß ist die Genauigkeit (Accuracy). Da alle Klassen gleich groß sind, wird sie nicht durch eine dominierende Klasse verzerrt. Zusätzlich ist sie das übliche Maß in Fashion-MNIST-Benchmarks [1].  
  
Der ergänzende Macro-F1-Score, das ungewichtete Mittel der klassenweisen F1-Scores [8], zeigt, ob einzelne Klassen deutlich schlechter erkannt werden.  
  
Beim CNN wird zusätzlich der Cross-Entropy-Loss verfolgt: Er ist die Zielfunktion des Trainings, berücksichtigt die Sicherheit der Vorhersagen und zeigt Overfitting früh an [6].
## 2.4 Random Forest

### 2.4.1 Methodenbeschreibung

Random Forest [2] ist ein Ensembleverfahren, das viele Entscheidungsbäume kombiniert. Einzelne Bäume sind instabil, da kleine Änderungen der Daten zu völlig anderen Bäumen führen. Im Ensemble entsteht jedoch ein robustes, gut generalisierendes Modell.  
  
Damit sich die Bäume unterscheiden, wird jeder auf einer Bootstrap-Stichprobe (Ziehen mit Zurücklegen) der Trainingsdaten trainiert, und an jedem Knoten wird nur eine zufällige Teilmenge der Merkmale betrachtet (hier $\sqrt{784} = 28$ Pixel). Die Vorhersage ist das Mittel über alle Bäume. Da sich die Fehler der gering korrelierten Bäume teilweise ausgleichen, sinkt die Varianz gegenüber einem Einzelbaum deutlich [2, 3].  
  
Er ist ohne Vorverarbeitung auf die Pixelwerte anwendbar, nutzt aber deren räumliche Anordnung nicht.
### 2.4.2. Hyperparameter-Auswahl

Variiert wurden drei Hyperparameter, die unterschiedliche Aspekte des Modells steuern:  
  
- **Anzahl Bäume** $∈ \{ 5, 25, 50, 100, 150, 200, 300, 350, 400 \}$: Mehr Bäume verringern die Varianz, erhöhen aber die Trainingszeit. Der Bereich reicht weit über den üblichen Standardwert von 100, um zu bestimmen, ab wann sich weitere Bäume nicht mehr lohnen.  
- **Aufteilungskriterium** ∈ {Gini, Entropie, Log-Loss}: Gini-Entropy $G = 1 - \sum_k p_k^2$ und Entropie $H = -\sum_k p_k \log p_k$ ($p_k$: Anteil der Klasse $k$ im Knoten) bevorzugen beide reine Knoten, gewichten gemischte Knoten aber unterschiedlich [3]. Log-Loss ist in der verwendeten Implementierung mit der Entropie identisch [11] und dient als Kontrolle.  
- **Maximale Baumtiefe** $∈ \{ 5, 10, 20, 40 \}$: Sie steuert die Komplexität der Bäume: Bei Tiefe 5 und 10 ist Underfitting zu erwarten, bei 20 und 40 können die Bäume die Trainingsdaten nahezu vollständig abbilden.

### 2.4.3. Parameteroptimierung

Als ein Suchalgortihmus für Parameteroptimierung wurde Grid Search ausgewählt. Bei einem kleinen, diskreten Suchraum führt dieser Algorithmus eine vollständige Suche über die angegebenen Parameterwerte für ein Klassifikationsmodell durch. 

Jede Kombination wurde mit stratifizierter 3-facher Kreuzvalidierung auf den Trainingsdaten bewertet: Die 60 000 Bilder werden in drei Teilmengen zerlegt, von denen jede einmal zur Validierung dient, während auf den übrigen 40 000 trainiert wird. Die Stratifizierung erhält in jeder Teilmenge die Klassenverteilung und verringert so die Varianz der Schätzung [4]. Drei statt fünf oder zehn Folds wurden aus Rechenzeitgründen gewählt (bereits 324 Trainingsläufe). Kriterium war die mittlere Validierungsgenauigkeit.

Die beste Kombination, mit 350 Bäumen, Entropie als Auswahlskriterium, Tiefe 40 (88,26 %; Log-Loss gleichauf), wurde auf allen Trainingsdaten neu trainiert, einmalig auf den Testdaten bewertet und heißt im Folgenden „Random Forest“.

## 2.5 CNN

### 2.5.1 Methodenbeschreibung

Convolutional Neural Networks (CNN) sind die etablierte Architektur für Bildklassifikation [5, 6]. Convolution-Schichten schieben kleine lernbare Filter über das Bild; da die Gewichte an jeder Position gleich sind, wird ein Merkmal wie eine Kante unabhängig von seiner Lage erkannt, mit weit weniger Parametern als in einem vollständig verbundenen Netz. Tiefere Schichten kombinieren einfache Merkmale zu komplexeren (Kragen, Ärmel, Sohle).

Das verwendete, an LeNet-5 [5] angelehnte Netz besteht aus:

- **zwei Convolution-Blöcken** aus je einer Convolution-Schicht (32 bzw. 16 Filter der Größe 3 × 3), ReLU-Aktivierung und Max-Pooling. Das Max-Pooling (Fenster 3 × 3, Schrittweite 2) behält je Fenster nur den größten Wert; es halbiert etwa die Auflösung, spart Rechenaufwand und macht die Merkmale robust gegenüber kleinen Verschiebungen [6].  
- **drei vollständig verbundenen Schichten** (120, 84, 10 Neuronen), die die Merkmale zu einer Klassenentscheidung kombinieren; Softmax wandelt die zehn Ausgaben in Klassenwahrscheinlichkeiten um.  
  
Das Netz hat nur 46 798 Parameter. Trainiert wurde mit Cross-Entropy-Verlust und stochastischem Gradientenabstieg mit Momentum (Lernrate 0,001, Momentum 0,9, Batches à 64 Bilder). Details: Notebook, Abschnitt 2.5.1.

### 2.5.2. Hyperparameter-Auswahl

Variiert wurde die Anzahl der Epochen. Sie steuert direkt den Übergang zwischen Under- und Overfitting: Nach zu wenigen Epochen sind die Muster noch nicht gelernt, nach zu vielen lernt das Netz Besonderheiten der Trainingsdaten auswendig [6]. Untersucht wurden alle Werte $n \in \{1, \dots, 100\}$; der Bereich wurde bewusst groß gewählt, um auch einen möglichen Beginn von Overfitting zu erfassen.

### 2.5.3. Hyperparameteroptimierung

Da ein Netz nach $k$ Epochen dem Netz nach $k-1$ Epochen plus einer Epoche entspricht, genügt ein einziger Trainingslauf über 100 Epochen, in dem nach jeder Epoche ein Checkpoint gespeichert wird. 

Alle Checkpoints wurden auf Trainings- und Testdaten ausgewertet und die Epochenzahl mit der höchsten Testgenauigkeit gewählt laut des Prinzips Early Stopping [6], wobei die Testdaten die Rolle der Validierungsmenge übernehmen (vgl. 2.2). Am besten war das Netz nach 95 Epochen; dieser Zustand heißt im Folgenden „CNN“.

# 3. Ergebnisse

## 3.1 Random Forest  
  
Die beste Konfiguration je Tiefe erreicht 77,8 % (Tiefe 5), 85,6 % (10), 88,2 % (20) und 88,3 % (40). Bei Tiefe 40 steigt die Genauigkeit von 83,9 % (5 Bäume) auf 87,8 % (50 Bäume), danach um weniger als 0,5 Prozentpunkte. Entropie und Log-Loss sind identisch, Gini liegt im Mittel 0,2 Prozentpunkte darunter. Ab Tiefe 20 liegt die Trainingsgenauigkeit über 99 %, bei Tiefe 40 bei 100 %.  
  
Auf den Testdaten erreicht der Random Forest eine Genauigkeit von **87,85 %** und einen Macro-F1-Score von **0,877**. Am besten erkannt werden Hose (F1 = 0,98), Sandale und Tasche (je 0,97), am schlechtesten Hemd (0,65), Pullover (0,79) und Mantel (0,80).  
  
![Random Forest – Validierungsgenauigkeit der Grid Search](figures/abb2_rf_grid_search.png)
  
## 3.2 CNN  
  
Die Testgenauigkeit des CNN (Abb. 3) steigt von 47 % (1 Epoche) über 80,9 % (10) und 87,3 % (30) langsam weiter und erreicht ihr Maximum von **90,35 %** nach 95 Epochen; dort ist auch der Testverlust minimal. Die Trainingsgenauigkeit beträgt dann 93,2 %, der Abstand zur Testgenauigkeit wächst von unter 1 auf 2,8 Prozentpunkte. Der Macro-F1-Score beträgt **0,904**.  
<!-- TODO: Klassenweise Werte des CNN ergänzen, sobald das Notebook (Abschnitt 3.2) einen classification_report  
     für das CNN ausgibt (z. B. „schwächste Klasse: Hemd, F1 = …“). -->  
![CNN – Genauigkeit und Verlust über die Epochen](figures/abb3_cnn_lernkurven.png)
  
## 3.3 Vergleich  
  
| Testdaten | Random Forest | CNN |  
|---|---|---|  
| Genauigkeit | 87,85 % | 90,35 % |  
| Macro-F1 | 0,877 | 0,904 |  
  
<!-- TODO (Anforderung „Visualisierung insbesondere der Endergebnisse“): Abb. 4 mit den Konfusionsmatrizen  
     beider Modelle auf den Testdaten ergänzen (Notebook, Abschnitt 3.3). -->


# 4. Diskussion

## 4.1 Vergleich von Random Forest Modelle

Die Baumtiefe beeinflusst die Genauigkeit am stärksten (Abb. 2). Bäume der Tiefe 5 können feine Unterschiede ähnlicher Kleidungsstücke nicht abbilden, wie die niedrige Trainingsgenauigkeit (maximal 78 %) zeigt. Ab Tiefe 10 sind die Blätter deutlich reiner (maximale Testgenauigkeit 89%) und ab Tiefe 20 nahezu rein.  
  
Die Anzahl der Bäume wirkt vor allem bis etwa 50. Das entspricht der Theorie: Mit wachsender Baumzahl konvergiert der Generalisierungsfehler gegen einen Grenzwert [2], weitere Bäume verringern nur noch die Restvarianz.  
  
Das Kriterium ist nachrangig; dass Gini nur knapp unter der Entropie liegt, deckt sich mit der Beobachtung, dass beide nur selten unterschiedlich aufteilen [12].

## 4.2 Overfitting

Underfitting trat bei beiden Verfahren auf (geringe Tiefe bzw. erste Epochen). Eine sinkende Validierungs- bzw. Testgenauigkeit bei steigender Komplexität ist dagegen nicht aufgetreten, aus unterschiedlichen Gründen:
  
- **Random Forest:** Die einzelnen tiefen Bäume sind durchaus überangepasst (Trainingsgenauigkeit 100 %, Validierung 88,3 %). Durch Bootstrap und zufällige Merkmalsauswahl machen sie aber unterschiedliche Fehler, die sich bei der Mittelung weitgehend aufheben; mehr Bäume führen daher nicht zu Overfitting [2, 3]. Die Kreuzvalidierung verhindert Overfitting nicht, sondern macht es bei der Modellauswahl erkennbar.  
- **CNN:** Das Netz ist klein (46 798 Parameter bei 60 000 Bildern), und die niedrige Lernrate bewirkt eine langsame Anpassung; selbst nach 100 Epochen liegt die Trainingsgenauigkeit erst bei 93 %. Nach Epoche 95 steigt der Testverlust jedoch leicht, und der Abstand zur Trainingsgenauigkeit wächst (Abb. 3): Das Netz nähert sich dem Übergang zum Overfitting.  
  
Einschränkend wurde die Epochenzahl anhand der Testdaten gewählt. 90,35 % ist damit das Maximum über 100 Kandidaten und leicht optimistisch; realistischer ist das Mittel der Epochen 90–100 (89,9 %), das weiterhin klar über dem Random Forest liegt.

## 4.3 Trainingsdauer

Bei beiden Verfahren wächst die Trainingsdauer etwa linear mit dem variierten Hyperparameter, der Genauigkeitsgewinn nimmt dagegen schnell ab (Notebook, Abschnitte 2.4.3 und 2.5.3):  
  
- **Random Forest:** 350 statt 50 Bäume (Tiefe 40) verlängern das Training pro Fold von ca. 22 s auf ca. 145 s, bringen aber nur 0,4–0,5 Prozentpunkte; 50–100 Bäume wären ein sinnvoller Kompromiss. Die Zeiten sind wegen paralleler Ausführung nur als Trend zu werten.  
- **CNN:** 89,5 % werden nach 62 Epochen (ca. 9 min) erreicht, die gewählten 95 Epochen dauern ca. 13 min. Die letzten 0,7 Prozentpunkte kosten also rund 50 % mehr Zeit.  

## 4.4 Vergleich der Methoden  
  
Das CNN übertrifft den Random Forest um 2,5 Prozentpunkte in der Genauigkeit und um 0,026 im Macro-F1-Score. Der Hauptgrund ist die Datenrepräsentation: Für den Random Forest ist jedes Pixel ein unabhängiges Merkmal; verschiebt sich ein Artikel um wenige Pixel, ändern sich alle Merkmale. Das CNN nutzt dagegen die räumliche Nachbarschaft und lernt verschiebungsrobuste Formmerkmale – genau die Details wie Kragen oder Ärmel, die die ähnlichen Oberbekleidungsklassen trennen (Abschnitt 2.1). Beim Random Forest entfallen entsprechend die meisten Fehler auf diese Klassen, vor allem auf Hemd.  
<!-- TODO: Satz zum CNN ergänzen, sobald klassenweise Werte vorliegen, z. B. „Auch beim CNN ist Hemd die  
     schwächste Klasse, der F1-Score steigt jedoch auf …“. -->  
Dennoch erreicht der Random Forest ohne Vorverarbeitung knapp 88 %. Das CNN verlangt mehr Entwurfsentscheidungen (Architektur, Optimierer, Lernrate) und eine GPU, liefert dafür aber mit einem sehr kleinen Modell die bessere Leistung.

# 5. Quellen  
  
[1] Xiao, H.; Rasul, K.; Vollgraf, R. (2017): *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747. https://arxiv.org/abs/1708.07747  
  
[2] Breiman, L. (2001): Random Forests. *Machine Learning* 45 (1), S. 5–32. https://doi.org/10.1023/A:1010933404324  
  
[3] Hastie, T.; Tibshirani, R.; Friedman, J. (2009): *The Elements of Statistical Learning.* 2. Aufl., New York: Springer. Kap. 9.2 (Entscheidungsbäume) und Kap. 15 (Random Forests).  
  
[4] Kohavi, R. (1995): A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. In: *Proceedings of the 14th International Joint Conference on Artificial Intelligence (IJCAI)*, S. 1137–1143.  
  
[5] LeCun, Y.; Bottou, L.; Bengio, Y.; Haffner, P. (1998): Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE* 86 (11), S. 2278–2324. https://doi.org/10.1109/5.726791  
  
[6] Goodfellow, I.; Bengio, Y.; Courville, A. (2016): *Deep Learning.* Cambridge, MA: MIT Press. Kap. 7.8 (Early Stopping), Kap. 8 (Optimierung), Kap. 9 (CNN). https://www.deeplearningbook.org  
  
[7] Géron, A. (2022): *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow.* 3. Aufl., Sebastopol: O'Reilly.  
  
[8] Sokolova, M.; Lapalme, G. (2009): A systematic analysis of performance measures for classification tasks. *Information Processing & Management* 45 (4), S. 427–437. https://doi.org/10.1016/j.ipm.2009.03.002  
  
[9] Pedregosa, F. et al. (2011): Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research* 12, S. 2825–2830.  
  
[10] Paszke, A. et al. (2019): PyTorch: An Imperative Style, High-Performance Deep Learning Library. In: *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, S. 8024–8035.  
  
[11] scikit-learn developers: *RandomForestClassifier* – Dokumentation, Version 1.9. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html (abgerufen am 07.12.2026).  
  
[12] Raileanu, L. E.; Stoffel, K. (2004): Theoretical Comparison between the Gini Index and Information Gain Criteria. *Annals of Mathematics and Artificial Intelligence* 41 (1), S. 77–93. https://doi.org/10.1023/B:AMAI.0000018580.96245.c6  
  
[13] scikit-learn developers: *GridSearchCV* – Dokumentation, Version 1.9. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html (abgerufen am 07.12.2026).  
  
[14] scikit-learn developers: *StratifiedKFold* – Dokumentation, Version 1.9. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html (abgerufen am 07.12.2026).