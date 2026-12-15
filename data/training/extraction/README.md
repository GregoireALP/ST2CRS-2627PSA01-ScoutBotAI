# Données d’extraction de critères

Le futur modèle Qwen2.5-1.5B-Instruct apprendra à produire une cible par demande de coach, au format de `CriteriaRequest` dans `src/criteria_schema.py`. Les joueurs et leurs chiffres resteront dans le catalogue. Le modèle apprend à comprendre une demande et à conserver son contexte, sans apprendre les attributs ou les valeurs marchandes des joueurs comme des faits à restituer.

## Organisation des données

| Emplacement | Contenu |
| --- | --- |
| `seeds_extraction.jsonl` | Demandes originales écrites par Anaëlle et Grégoire. Les annotations rédigées avec assistance sont signalées et relues. |
| `train_synthetic.jsonl` | Variantes du pilote produites à partir des seules familles d’entraînement. |
| `pilot_validation.jsonl` | Dialogues originaux réservés à l’évaluation du pilote. |
| `test_extraction.jsonl` | Test indépendant, rédigé sans consulter les exemples ou les prompts de génération, et réservé à l’évaluation. |

Les exemples manuels portent un champ `split` qui permet de construire les ensembles d’entraînement et de validation à partir des familles retenues. Les exports destinés au notebook seront dérivés de ces fichiers. Les exemples pédagogiques de ce guide sont exclus des trois ensembles.

Le format est du JSONL UTF-8. Chaque ligne est un objet JSON et représente un dialogue complet, qui peut n’avoir qu’un seul tour. `target` est un objet JSON, directement vérifiable avec `CriteriaRequest`. Le prétraitement le convertira en texte seulement lorsque le tokenizer en aura besoin.

| Clé | Rôle |
| --- | --- |
| `id` | Identifiant unique de cette conversation. |
| `family_id` | Identifiant du scénario d’origine, partagé par toutes ses paraphrases ou variantes, y compris si plusieurs tours en dérivent. |
| `split` | `train`, `validation` ou `test`. `demo` est réservé aux exercices hors corpus de ce guide. |
| `source.kind` | `manual` pour le texte écrit par un membre du binôme, `synthetic` pour une variante produite avec un modèle, `demo` pour une illustration non retenue. |
| `source.utterances_by` et `source.annotation` | Provenance du texte et mode de rédaction de l’annotation. `annotation` vaut `human`, `assisted` ou `generated` selon le travail effectué. |
| `source.review_status` et `source.reviewed_by` | Relecture `pending` ou `approved`, avec le nom de la personne qui a confirmé l’annotation. Seules les lignes approuvées sont éligibles à un export d’entraînement. |
| `turns[].user` | Texte original du coach. |
| `turns[].target` | Objet JSON attendu pour ce tour. Les champs absents restent absents. `null` indique une suppression explicite dans un affinage. |
| `turns[].reply` | Réponse visible facultative qui explique le tour suivant, par exemple la question posée pour lever une ambiguïté. Ce texte appartient au contexte et n’est pas une cible d’extraction. |

Dans cet exercice, le premier tour demande un joueur comme Rodri puis le coach précise le club après une relance. La seconde cible complète la demande restée en attente et conserve le budget. Un `refine` serait destiné à une recherche déjà active. Les deux tours restent dans la même ligne et dans la même famille.

```jsonl
{"id":"demo-rodri","family_id":"demo-rodri","split":"demo","source":{"kind":"demo","utterances_by":"assistant","annotation":"assisted","review_status":"pending"},"turns":[{"user":"Un profil comme Rodri, avec un budget de 20 millions maximum.","target":{"intent":"similar","filters":{"max_budget_eur":20000000},"players":[{"name":"Rodri"}]},"reply":"Tu parles de Rodri de Manchester City ou de celui du Real Betis ?"},{"user":"Celui du Betis.","target":{"intent":"similar","filters":{"max_budget_eur":20000000},"players":[{"name":"Rodri","club":"Real Betis"}]}}]}
```

## Préparation des entrées Qwen

Les données sont **annotées** quand une personne associe une demande à une cible vérifiée. En **apprentissage supervisé**, l’*input* est l’instruction d’extraction, le contexte accessible avant le tour et le message actuel. L’*output* est le JSON de ce seul tour. Un exemple d’entraînement correspond donc à un tour annoté. Une conversation de trois tours peut fournir trois couples entrée-cible et sa partition reste la même pour les trois.

Pour le futur notebook, projeter chaque tour vers les champs conversationnels `prompt` et `completion` de TRL. Le `prompt` aura une instruction `system`, les tours précédents en ordre chronologique et le texte du tour actuel en `user`. Un ancien tour `assistant` contient sa cible JSON sérialisée et, si elle existe, la relance visible avec un repère de texte fixe. La `completion` contient un seul message `assistant` avec le JSON sérialisé du tour actuel. Une partie future de la conversation ou la cible actuelle ne doit pas être insérée dans le `prompt`. Le même format d’information devra être fourni au modèle en utilisation.

Appliquer le gabarit du tokenizer de Qwen dans le notebook. Vérifier visuellement un exemple rendu et inspecter les étiquettes avant de lancer une époque. L’option `completion_only_loss=True` de TRL doit limiter l’apprentissage aux jetons de la cible. Cela reprend l’idée du TP3 où les labels du contexte sont masqués avec `-100`. Le TP4 fournit le lien avec le transfert depuis un modèle préentraîné et les jeux de validation et de test distincts. [Format TRL](https://huggingface.co/docs/trl/dataset_formats) · [Perte sur la complétion](https://huggingface.co/docs/trl/sft_trainer#train-on-completion-only) · [Carte du modèle Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## Atelier d’annotation

1. Écrire la demande comme un coach. Choisir l’intention avant de remplir les détails.
2. Mettre les limites impératives dans `filters`. Mettre les qualités ou souhaits dans `preferences`. Les plafonds en euros et les bornes d’âge s’expriment par des entiers. Réutiliser les codes et libellés validés dans le contrat.
3. Renseigner seulement les champs exprimés ou nécessaires à la résolution de l’intention. Un budget absent dans une recherche par poste ne demande pas de relance. Une cible `similar` sans joueur résolu ou un `compare` à un seul joueur doit rester annotable. Le besoin de précision est un résultat de dialogue attendu.
4. Pour une recherche active, annoter le **changement** avec `refine`. Omettre un champ conserve sa valeur. Une valeur fournie remplace la précédente. `null` supprime le filtre ou la préférence. Un champ inconnu à clarifier n’est pas une suppression.
5. Soumettre la cible à `CriteriaRequest.model_validate_json`, puis vérifier sa cohérence avec le catalogue et les tours précédents. `ClarificationNeeded` peut être le résultat prévu du scénario. Un JSON syntaxiquement valide peut tout de même contenir un montant, une intention ou un rôle que le coach n’a pas exprimé. La relecture humaine couvre ces écarts.

Pour constituer les 5 à 10 exemples manuels par membre prévus par la V2, les prochains scénarios utiles sont une comparaison incomplète puis complétée, un homonyme suivi du club qui le distingue, une recommandation avec préférence et plafond, un affinage qui retire un critère, un « plus jeune » qui exige une borne, une question purement tactique et une demande hors sujet. Le même dialogue peut couvrir plusieurs de ces cas. Le code `tactical_advice` ne contient que l’intention. Le texte original reste dans `user` pour le futur routage. `out_of_scope` ne remet pas la recherche à zéro.

Le fichier de départ contient six dialogues et neuf tours cibles. Anaëlle a rédigé les demandes puis validé les annotations proposées avec assistance. Les six intentions sont couvertes. Le code ci-dessous peut être exécuté depuis la racine avec le Python du venv pour revérifier la structure des prochaines cibles. La résolution des joueurs, les relances et la fusion des tours se contrôlent ensuite avec les fonctions du contrat.

```python
import json
from pathlib import Path

from src.criteria_schema import CriteriaRequest

path = Path("data/training/extraction/seeds_extraction.jsonl")
with path.open(encoding="utf-8") as file:
    for line in file:
        dialogue = json.loads(line)
        for turn in dialogue["turns"]:
            request = CriteriaRequest.model_validate(turn["target"])
            print(dialogue["id"], request.intent)
```

## Variantes, partitions et traçabilité

- **Entraînement.** Les couples entrée-cible de ce groupe servent à ajuster le modèle. Partir de scénarios écrits et validés, puis tirer ou réutiliser des cibles réalistes compatibles avec le catalogue. Générer quelques reformulations par cible. Demander au générateur de produire le texte uniquement. Garder la cible sous contrôle du binôme. Sur les dialogues, la reformulation doit préserver le référent, les ajouts, les suppressions et l’ordre des tours.
- **Validation.** Les exemples de familles à part servent à comparer les essais et à ajuster les choix de prompt ou de fine-tuning. Ils ne servent pas à entraîner ni à produire les variantes d’entraînement. À très petit effectif, attendre d’avoir des familles distinctes plutôt que de découper une conversation en plusieurs partitions.
- **Test indépendant.** Demander des formulations nouvelles à des personnes qui n’ont pas vu les exemples ni le prompt de génération. Relire et annoter ces demandes avec le contrat, puis réserver le jeu au bilan avant/après, hors réglage et génération. Le gel du test peut être repéré par la référence Git. Le test doit couvrir les intentions et les tours importants réellement évalués.
- Attribuer une partition à chaque `family_id` **avant** de produire les variantes. Un dialogue, ses reformulations, ses cibles dérivées et ses tours héritent de cette partition. Contrôler que les familles sont disjointes, puis relire les doublons textuels ou paraphrases proches entre partitions. Un découpage aléatoire des lignes après augmentation risquerait de faire passer une reformulation en test alors que son scénario est déjà connu.
- Pour le synthétique, conserver `parent_id`, `family_id`, modèle et version de génération, référence du prompt, date, seed si disponible et relecteur dans les métadonnées source. Compter les lignes générées, rejetées et retenues. Faire valider chaque variante de l’essai court par un membre du binôme. Pour une génération plus large, documenter l’échantillon relu et les erreurs observées. Une variante qui rend facultatif un plafond, change un poste ou résout un homonyme sans indice doit être écartée ou réannotée sous une nouvelle cible.

## Cadre académique et passage à Colab

Les consignes officielles imposent une contribution personnelle et des références pour les idées externes. Le binôme écrit les demandes initiales et contrôle les annotations. Dans le rapport, indiquer ce que le générateur et l’assistance à l’annotation ont apporté, ainsi que l’origine des exemples de test. Le 15 décembre 2026, Anaëlle a confirmé que la professeure autorise les variantes synthétiques pour le pilote avec provenance et relecture humaine. Le format de déclaration attendu dans le rapport reste à consigner. Les TP servent de références techniques et leurs fichiers restent dans `references/`.

### Règles de génération du pilote

Conserver la logique de chacun des six dialogues de départ et écrire quelques variantes. Changer les formulations et, dans le scénario d’origine, les postes ou préférences applicables, les bornes ou les références vérifiées dans le catalogue. Faire figurer explicitement dans le texte chaque changement qui apparaît dans le JSON. Pour les dialogues multi-tours, garder le rôle du tour suivant et laisser les clés absentes intactes. Les relances apparaissent dans le contexte des tours suivants. Reprendre le `family_id` et indiquer le dialogue d’origine dans `source.parent_id`. Vérifier Pydantic et le catalogue, puis laisser le statut en attente jusqu’à la relecture humaine. Les dialogues de validation ne servent pas à produire des variantes.

Le lot du pilote comprend neuf cibles issues des exemples initiaux et 41 cibles synthétiques. Les deux dialogues originaux de validation représentent trois cibles. Le [notebook Colab](../../../notebooks/01_pilote_qlora.ipynb) charge uniquement les dialogues approuvés et contrôle la séparation. L’essai V2 prévoit QLoRA et une époque pour contrôler le chargement, l’exécution sur GPU et la sauvegarde puis le rechargement de l’adaptateur. La qualité d’extraction sera appréciée ultérieurement sur le test indépendant, avec le taux de JSON valides et des critères corrects avant/après.
