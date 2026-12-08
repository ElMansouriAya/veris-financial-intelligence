# VERIS — Présentation du dashboard

Le dashboard VERIS est l'interface de pilotage de la simulation financière. Il rassemble en
un seul écran l'activité simulée, les prévisions de revenu, les indicateurs de risque et un
assistant conversationnel. Les données affichées sont simulées : elles ne représentent pas
les comptes réels d'une entreprise.

## L'écran principal

### Barre de pilotage

La barre supérieure affiche l'état de la simulation et le jour courant. Les commandes
permettent de lancer, mettre en pause ou redémarrer la lecture, ainsi que de sauter
directement à certains jours avec **Jump to…**.

Les filtres **Company type** et **Scenario** modifient le profil simulé. Le revenu mensuel de
base est de **85 000** par défaut; le crayon permet de saisir puis d'appliquer une autre valeur.
L'application régénère alors la simulation avec ce nouveau paramètre.

### Activité et indicateurs clés

Les cartes de synthèse donnent un aperçu de la situation au jour sélectionné :

| Carte | Ce qu'elle présente |
|---|---|
| Current Regime | Régime économique détecté et probabilité de stress |
| Cumulative Revenue | Revenu cumulé et évolution récente |
| Daily Revenue | Revenu journalier et variation par rapport à la veille |
| Orders / Clients | Volume de commandes et nombre de clients |
| VaR 95 % et ES 95 % | Mesures de pertes potentielles |
| Max Drawdown | Baisse maximale observée sur la fenêtre affichée |

Les valeurs et tendances se mettent à jour avec la progression de la simulation.

### Revenue Forecast

Le graphique compare le revenu observé aux projections et à leurs intervalles
d'incertitude. Les contrôles permettent de choisir l'horizon (**30, 60, 90, 180 ou 270 jours**)
et la présentation :

- **Daily** montre les mouvements journaliers, le passé observé et la projection à venir.
- **Cumulative** montre les revenus cumulés ; les variations y sont naturellement plus lissées.

Le badge identifie la source de la projection : **MODEL** indique une prévision de modèle
entraîné, avec sa famille, tandis que **HEURISTIC** indique une projection de repli. Les
indicateurs MASE et Coverage résument les performances observées lorsqu'il y a suffisamment
de prévisions arrivées à échéance. Une note sous le graphique précise les éventuelles
limites de couverture ou la raison du mode heuristique.

### Risque et scénarios

**Risk Intelligence** visualise l'évolution du score de risque et son seuil d'alerte.
**Monte Carlo Stress Testing** compare l'impact attendu de scénarios simulés. Ces panneaux
complètent les indicateurs de risque des cartes de synthèse.

La carte **VERIS Intelligence** résume l'état courant de la simulation et signale les alertes
ou évolutions à surveiller.

## Assistant conversationnel

Le panneau **VERIS AI Analyst** permet de poser des questions sur la simulation affichée :
son régime, ses risques, ses revenus ou ses prévisions. L'assistant reçoit le contexte
courant du dashboard et distingue une projection de modèle d'une projection heuristique.
L'indicateur en haut du panneau signale si la dernière réponse vient de Groq ou du mode local.

## Parcours conseillé

1. Choisir un type d'entreprise et un scénario.
2. Lancer la simulation, ou utiliser **Jump to…** pour atteindre rapidement un jour.
3. Examiner les cartes d'activité et de risque.
4. Choisir un horizon dans **Revenue Forecast**, puis comparer les vues **Daily** et
   **Cumulative**.
5. Interroger **VERIS AI Analyst** pour obtenir une synthèse contextualisée.

Les détails sur la génération des données, les modèles, les seuils de validation, le cache,
Groq et l'API sont documentés dans le `README.md` principal.
