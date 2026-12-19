"""Write the separately proposed development and assessment questions."""

import csv
import json
from pathlib import Path

from src.criteria_schema import CriteriaRequest


#each question is individually written; the compact labels are expanded into the existing contract
DEVELOPMENT = """Je cherche un stoppeur entre 24 et 29 ans, avec un bon jeu de tête.|position=CB;min_age=24;max_age=29;attributes=Heading Accuracy
Petit budget de 2,5 millions, un arrière gauche qui sait centrer.|position=LB;max_budget_eur=2500000;attributes=Crossing
Salut ! Il nous faut un ailier droit de moins de 24 ans, à 19 M€ max, très rapide au démarrage et bon dribbleur.|position=RW;max_age=23;max_budget_eur=19000000;attributes=Acceleration,Dribbling
Un gardien de 30 ans minimum, 11 M€ max, solide sur les prises de balle et bon sur les plongeons.|position=GK;min_age=30;max_budget_eur=11000000;attributes=GK Handling,GK Diving
Je peux aller jusqu'à 18 millions pour un milieu défensif, priorité aux interceptions.|position=CDM;max_budget_eur=18000000;attributes=Interceptions
Recrute-moi un avant-centre qui a de la force et qui finit bien ses occasions.|position=ST;attributes=Strength,Finishing
Un joueur dans les 5 millions maximum, peu importe le poste.|max_budget_eur=5000000
MC impérativement gaucher, 22-28 ans, bon contrôle de balle et passes courtes fiables.|position=CM;foot=Left;min_age=22;max_age=28;attributes=Ball Control,Short Passing
Je préfère un arrière droit gaucher mais ce n'est pas obligatoire.|position=RB;pref_foot=Left
On a besoin d'un milieu offensif avec une belle vision du jeu et des passes courtes fiables.|position=CAM;attributes=Vision,Short Passing
Notre gardien doit être bon dans les plongeons et les réflexes.|position=GK;attributes=GK Diving,GK Reflexes
Un joueur d'au moins 27 ans, budget 9 M€ au maximum.|min_age=27;max_budget_eur=9000000
Je veux un ailier gauche capable de garder son équilibre en dribblant.|position=LW;attributes=Balance,Dribbling
Il me manque un milieu droit, moins de 6 millions, avec de l'endurance et une bonne vitesse de pointe. Pas besoin d'un bon centreur.|position=RM;max_budget_eur=5999999;attributes=Stamina,Sprint Speed
T'aurais un milieu gauche de plus de 20 ans, en Bundesliga, avec le PlayStyle Technical et un bon équilibre ?|position=LM;min_age=21;league=Bundesliga;play_styles=Technical;attributes=Balance
Pas de limite de budget, un central qui sait tacler debout.|position=CB;attributes=Standing Tackle
On cherche un latéral droit qui réussit ses tacles glissés.|position=RB;attributes=Sliding Tackle
Un attaquant à 21 millions maximum qui reprend bien les ballons de volée et sait finir, plutôt droitier.|position=ST;max_budget_eur=21000000;attributes=Volleys,Finishing;pref_foot=Right
Pour les penalties, j'aimerais un milieu offensif spécialiste.|position=CAM;attributes=Penalties
Je veux un milieu défensif dont les passes longues sont précises.|position=CDM;attributes=Long Passing
Priorité au sang-froid pour notre défenseur central.|position=CB;attributes=Composure
Un ailier droit qui donne de l'effet au ballon.|position=RW;attributes=Curve
Trouve un milieu central, 18 à 25 ans, puissant dans ses frappes et capable de tirer de loin, sans limite de budget.|position=CM;min_age=18;max_age=25;attributes=Shot Power,Long Shots
Pour mon attaque, cherche un buteur avec un bon placement offensif.|position=ST;attributes=Positioning
J'aimerais un gardien qui relance bien au pied.|position=GK;attributes=GK Kicking
Le nouveau portier doit bien se placer dans sa cage.|position=GK;attributes=GK Positioning
Un défenseur central qui saute haut et anticipe son placement défensif.|position=CB;attributes=Jumping,Def Awareness
Pour les coups francs directs, un ailier gauche précis.|position=LW;attributes=Free Kick Accuracy
Je cherche un milieu offensif capable de tirer de loin.|position=CAM;attributes=Long Shots
Un milieu droit qui contrôle bien le ballon à la réception.|position=RM;attributes=Ball Control
Je privilégie l'agressivité au duel chez mon milieu défensif.|position=CDM;attributes=Aggression
Bonj, il me faut un arrière gauche réactif aux changements de situation, pas plus de 8 M€, en priorité bon dans les tacles glissés.|position=LB;max_budget_eur=8000000;attributes=Reactions,Sliding Tackle
Une pointe agile dans ses changements de direction.|position=ST;attributes=Agility
À droite, un ailier pour fixer le latéral adverse ; excellente vitesse de pointe et bons centres, max 26 ans.|position=RW;tactical_role=ailier de débordement;attributes=Sprint Speed,Crossing;max_age=26
Je voudrais un milieu central endurant.|position=CM;attributes=Stamina
Je n'ai pas arrêté le poste, mais je veux une très bonne note globale de vitesse et 15 M€ au plus. Ne filtre pas sur le pied.|attributes=PAC;max_budget_eur=15000000
Je privilégie la note globale de défense chez mon central.|position=CB;attributes=DEF
Une bonne note de tir tous types confondus pour mon avant-centre.|position=ST;attributes=SHO
Trouve un milieu central avec une note générale de passe élevée.|position=CM;attributes=PAS
Je veux une bonne note globale en dribble, poste d'ailier gauche.|position=LW;attributes=DRI
Notre milieu défensif doit avoir une excellente note physique générale.|position=CDM;attributes=PHY
Il me faut un gardien, pas forcément jeune, à 4 millions maximum.|position=GK;max_budget_eur=4000000
Un milieu offensif de 19 à 23 ans qui joue en Ligue 1.|position=CAM;min_age=19;max_age=23;league=Ligue 1 McDonald's
Je veux un arrière droit du PSG.|position=RB;club=Paris SG
Un joueur de Premier League, obligatoirement droitier. Je ne veux surtout pas imposer de limite d'âge.|league=Premier League;foot=Right
Je cherche un attaquant de 28 ans au moins, mais pas plus de 34 ans.|position=ST;min_age=28;max_age=34
Il nous faudrait un milieu défensif, un budget de 750 000 euros maximum.|position=CDM;max_budget_eur=750000
Slt, ailier gauche stp, peu importe le pied fort. C'est pour jouer en ailier qui repique, privilégie le dribble.|position=LW;tactical_role=ailier qui repique;attributes=Dribbling
Une recrue centrale de défense, je préfère un droitier.|position=CB;pref_foot=Right
Je cherche un gardien ou un défenseur central, je n'ai pas encore décidé.|clarify=filters.position
Il me faut un arrière gauche avec du rythme, je n'ai pas encore tranché l'âge maximum.|position=LB;clarify=filters.max_age;attributes=PAC
Pour le poste de milieu offensif, un joueur de Bundesliga, avec PlayStyle Incisive Pass et de la vision, maximum 32 M€.|position=CAM;league=Bundesliga;play_styles=Incisive Pass;attributes=Vision;max_budget_eur=32000000
On a 12 M€ pour une pointe, sans exigence d'âge ou de qualité particulière.|position=ST;max_budget_eur=12000000
Un milieu central de 25 ans exactement.|position=CM;min_age=25;max_age=25
Un milieu gauche à moins d'un million, gaucher exigé.|position=LM;max_budget_eur=999999;foot=Left
Recommande-moi un joueur de 22 ans ou plus, doué pour les passes courtes et longues.|min_age=22;attributes=Short Passing,Long Passing
Je veux un ailier droit qui peut jouer pour notre pressing intense.|position=RW;tactical_role=ailier droit dans un pressing intense
Je cherche une recrue mais je ne sais pas du tout quel poste choisir.|clarify=filters.position
Un défenseur de l'axe avec le PlayStyle Intercept.|position=CB;play_styles=Intercept
Pour mon milieu offensif, un bon toucher de balle et une bonne vision.|position=CAM;attributes=Ball Control,Vision
Je souhaite comparer Pedri et Jamal Musiala.|compare;players=Pedri,Jamal Musiala
Quelles différences entre Mike Maignan et Alisson ?|compare;players=Mike Maignan,Alisson
Fais-moi un comparatif de Declan Rice et Federico Valverde.|compare;players=Declan Rice,Federico Valverde
Entre Bukayo Saka et Florian Wirtz, montre-moi les profils.|compare;players=Bukayo Saka,Florian Wirtz
Compare Vini Jr. à Achraf Hakimi.|compare;players=Vini Jr.,Achraf Hakimi
J'hésite entre Jude Bellingham et Bruno Fernandes, compare-les.|compare;players=Jude Bellingham,Bruno Fernandes
Je voudrais comparer Erling Haaland à un autre joueur, je ne sais pas encore lequel.|compare;players=Erling Haaland;clarify=players
Peux-tu établir un comparatif Pedri / Florian Wirtz ?|compare;players=Pedri,Florian Wirtz
Compare les notes globales d'Alisson et Virgil van Dijk.|compare;players=Alisson,Virgil van Dijk
Comparaison de deux joueurs, je te donnerai les noms après.|compare;clarify=players
Je cherche une alternative à Bukayo Saka, moins de 35 millions.|similar;players=Bukayo Saka;max_budget_eur=34999999
Des profils proches de Mike Maignan, de 25 ans au moins.|similar;players=Mike Maignan;min_age=25
Trouve un joueur comparable à Pedri dans le style, plutôt gaucher.|similar;players=Pedri;pref_foot=Left
Qui ressemble à Federico Valverde pour un budget de 20 millions maximum ?|similar;players=Federico Valverde;max_budget_eur=20000000
J'aimerais un profil similaire à Florian Wirtz.|similar;players=Florian Wirtz
Un remplaçant du même type qu'Achraf Hakimi, en Ligue 1.|similar;players=Achraf Hakimi;league=Ligue 1 McDonald's
Trouve des joueurs qui ressemblent à Rodri de Manchester City.|similar;players=Rodri@Manchester City
Des alternatives à Bruno Fernandes qui ont une bonne vision du jeu.|similar;players=Bruno Fernandes;attributes=Vision
Je voudrais un profil similaire, mais je n'ai pas encore choisi le joueur de référence.|similar;clarify=players
Quel joueur a un profil similaire à celui de William Saliba, âgé de 23 ans maximum ?|similar;players=William Saliba;max_age=23
Finalement, fixe la limite à 10 millions.|refine;max_budget_eur=10000000
Enlève la contrainte de budget.|refine;max_budget_eur=null
Je veux maintenant au moins 24 ans.|refine;min_age=24
Au lieu de l'âge maximum, retire cette limite.|refine;max_age=null
Passe plutôt sur un arrière droit.|refine;position=RB
Réduis le budget mais je ne sais pas encore à combien.|refine;clarify=filters.max_budget_eur
Remplace complètement ma préférence de vitesse globale par la qualité des centres, sans conserver la vitesse.|refine;attributes=Crossing
Oublie mes préférences de qualités.|refine;attributes=null
Ne tiens plus compte du pied exigé.|refine;foot=null
Retire l'obligation du pied droit ; finalement je préfère un gaucher, sans obligation.|refine;foot=null;pref_foot=Left
Comment organiser un bloc médian face à une équipe qui joue large ?|tactical_advice
Quels sont les avantages d'un milieu à trois quand on subit le pressing ?|tactical_advice
Comment demander à mon attaquant de participer à la première ligne de pression ?|tactical_advice
Quelle différence tactique entre un ailier qui fixe et un ailier qui rentre ?|tactical_advice
Comment travailler les transitions après récupération ?|tactical_advice
Quel est le prix d'un abonnement au cinéma ?|out_of_scope
Peux-tu traduire ce poème en italien ?|out_of_scope
Quel temps fera-t-il à Nantes ce week-end ?|out_of_scope
Comment fonctionne la règle du hors-jeu semi-automatique ?|out_of_scope
Donne-moi la capitale de l'Islande.|out_of_scope"""


#these questions are authored separately and held out from rule development
TEST = """Avec 14 millions maximum, je veux un numéro neuf de 26 à 31 ans qui sait conclure les occasions et orienter ses têtes avec précision.|position=ST;max_budget_eur=14000000;min_age=26;max_age=31;attributes=Finishing,Heading Accuracy
Bonsoir, un latéral gauche plutôt droitier, qui sait déposer des centres précis et accélérer sur les premiers mètres. Il doit pouvoir servir de latéral offensif.|position=LB;pref_foot=Right;attributes=Crossing,Acceleration;tactical_role=latéral offensif
Mon staff veut un portier âgé de plus de 25 ans, sûr dans ses arrêts réflexes.|position=GK;min_age=26;attributes=GK Reflexes
Défenseur central, 7 M€ au plus et capable de lire les trajectoires pour intercepter.|position=CB;max_budget_eur=7000000;attributes=Interceptions
Il me faut quelqu'un à 3 millions maximum, sans autre contrainte.|max_budget_eur=3000000
Je privilégie un milieu droit très endurant et qui démarre vite sur les premiers mètres.|position=RM;attributes=Stamina,Acceleration
Milieu axial obligatoirement droitier, entre 21 et 26 ans.|position=CM;foot=Right;min_age=21;max_age=26
Je cherche un ailier gauche de 19 à 27 ans qui sait mettre de la rotation dans ses ballons et enchaîner les dribbles, avec le PlayStyle Finesse Shot.|position=LW;min_age=19;max_age=27;attributes=Curve,Dribbling;play_styles=Finesse Shot
Une recrue de moins de 20 ans, peu importe le poste.|max_age=19
J'ai besoin d'un milieu défensif maître des tacles debout et des tacles glissés.|position=CDM;attributes=Standing Tackle,Sliding Tackle
Un milieu offensif qui voit des solutions de passe avant ses partenaires et maîtrise le premier contrôle. Il nous faut un meneur de jeu, budget 23 M€ grand max.|position=CAM;attributes=Vision,Ball Control;tactical_role=meneur de jeu;max_budget_eur=23000000
Si possible un gardien gaucher, plafond fixé à 6,5 millions.|position=GK;pref_foot=Left;max_budget_eur=6500000
Une pointe qui sait frapper de loin et avec puissance.|position=ST;attributes=Long Shots,Shot Power
Pour jouer derrière, je cherche un arrière droit qui a de bons appuis et change vite de direction.|position=RB;attributes=Agility
Notre nouveau milieu gauche doit conserver le ballon grâce à son premier contrôle et tenir tout le match. 20 ans ou plus, pas besoin de pied fort imposé.|position=LM;attributes=Ball Control,Stamina;min_age=20
Un défenseur central avec une bonne note générale de défense et une détente importante.|position=CB;attributes=DEF,Jumping
Un ailier droit avec une note globale de dribble élevée, 16 M€ maximum.|position=RW;attributes=DRI;max_budget_eur=16000000
Dis, un MC avec qualité de passe globale élevée et PlayStyle Tiki Taka, 10 M€ max, pas besoin d'une bonne note de tir.|position=CM;attributes=PAS;play_styles=Tiki Taka;max_budget_eur=10000000
T'aurais pas une piste pour un attaquant qui peut garder son calme sous pression et tenir les contacts, sans dépasser 29 ans ?|position=ST;attributes=Composure,Strength;max_age=29
Pour mon gardien, la priorité va à la précision de ses dégagements au pied.|position=GK;attributes=GK Kicking
Je cherche un arrière gauche qui évolue en Liga, moins de 10 millions.|position=LB;league=LALIGA EA SPORTS;max_budget_eur=9999999
Un joueur de Liverpool, âgé de 28 ans ou plus.|club=Liverpool;min_age=28
Le budget est serré, maximum 600 000 euros, pour un milieu défensif.|max_budget_eur=600000;position=CDM
Un milieu offensif de 24 ans tout juste.|position=CAM;min_age=24;max_age=24
Je veux un défenseur central du championnat italien, gaucher obligatoire.|position=CB;league=Serie A Enilive;foot=Left
Notre ailier droit devra être précis sur les reprises de volée.|position=RW;attributes=Volleys
Un avant-centre qui sait se placer devant le but et garder sa stabilité après un contact.|position=ST;attributes=Positioning,Balance
Un milieu gauche avec une bonne note physique dans son ensemble et un bon équilibre. Pas de préférence pour le pied, je veux surtout ces deux qualités.|position=LM;attributes=PHY,Balance
Je voudrais un gardien ou un milieu défensif, je n'ai pas encore décidé lequel recruter.|clarify=filters.position
Le poste de milieu central est arrêté, mais je ne sais pas encore quel âge minimum fixer.|position=CM;clarify=filters.min_age
Mets côte à côte les profils de Jude Bellingham et Declan Rice.|compare;players=Jude Bellingham,Declan Rice
Peux-tu opposer les caractéristiques de Virgil van Dijk à celles de William Saliba ?|compare;players=Virgil van Dijk,William Saliba
Sur les qualités principales, comment se distinguent Florian Wirtz et Jamal Musiala ?|compare;players=Florian Wirtz,Jamal Musiala
J'aimerais un comparatif avec Alisson comme premier joueur, le second reste à déterminer.|compare;players=Alisson;clarify=players
Affiche les notes de Federico Valverde et de Pedri dans le même tableau.|compare;players=Federico Valverde,Pedri
Je veux trouver un profil du type de Vini Jr. à 25 millions au plus.|similar;players=Vini Jr.;max_budget_eur=25000000
Quel joueur est proche de celui de Mike Maignan en qualités, jusqu'à 28 ans ?|similar;players=Mike Maignan;max_age=28
Des pistes qui rappellent Jude Bellingham, dans le championnat espagnol.|similar;players=Jude Bellingham;league=LALIGA EA SPORTS
Je voudrais chercher quelqu'un du même style que Rodri du Betis.|similar;players=Rodri@Real Betis
J'ai en tête un joueur de référence, je donnerai son nom ensuite. Recherche des profils similaires.|similar;clarify=players
Je peux monter un peu plus haut : 17 millions désormais.|refine;max_budget_eur=17000000
Ne garde finalement aucune borne minimale d'âge.|refine;min_age=null
Remplace le poste voulu par un ailier gauche.|refine;position=LW
Je ne souhaite plus filtrer par championnat.|refine;league=null
Fais plutôt descendre la limite d'âge, je n'ai pas encore de chiffre.|refine;clarify=filters.max_age
Comment empêcher les latéraux adverses de créer un surnombre sur les côtés ?|tactical_advice
Quels déplacements demander au numéro neuf pour libérer un espace entre les lignes ?|tactical_advice
Comment rester compact quand on recule vers notre propre surface ?|tactical_advice
Quel a été le vainqueur de la dernière Coupe du monde ?|out_of_scope
Est-ce que tu peux me conseiller une recette de soupe ?|out_of_scope"""


HISTORIES = {
    "HD": [
        "On cherche un avant-centre à 6 millions max.|position=ST;max_budget_eur=6000000",
        "Un gardien de 28 ans au plus, à 9 millions maximum.|position=GK;max_age=28;max_budget_eur=9000000",
        "Il nous faut un arrière gauche de moins de 30 ans.|position=LB;max_age=29",
        "Cherche un milieu défensif, maximum 27 ans, bon intercepteur.|position=CDM;max_age=27;attributes=Interceptions",
        "Je cherche un arrière gauche de 21 à 29 ans.|position=LB;min_age=21;max_age=29",
        "Un milieu offensif avec une bonne vision, plafond 35 millions.|position=CAM;attributes=Vision;max_budget_eur=35000000",
        "Je cherche un ailier droit avec une excellente vitesse globale.|position=RW;attributes=PAC",
        "Un milieu central endurant et bon passeur court.|position=CM;attributes=Stamina,Short Passing",
        "Un défenseur central obligatoirement gaucher.|position=CB;foot=Left",
        "Un milieu droit impérativement droitier, moins de 25 ans.|position=RM;foot=Right;max_age=24",
    ],
    "HT": [
        "Notre prochain milieu gauche doit coûter 12 millions au plus.|position=LM;max_budget_eur=12000000",
        "Recommande un défenseur central de 25 à 33 ans, solide sur les duels aériens.|position=CB;min_age=25;max_age=33;attributes=Heading Accuracy",
        "Un ailier droit rapide en Premier League.|position=RW;attributes=PAC;league=Premier League",
        "Je voudrais un gardien de Liga à 5 millions maximum.|position=GK;league=LALIGA EA SPORTS;max_budget_eur=5000000",
        "Il nous manque un numéro neuf de 31 ans maximum qui sait finir.|position=ST;max_age=31;attributes=Finishing",
    ],
}


def build_questions(text, prefix):
    rows = []
    for line in text.splitlines():
        question, labels = line.split("|", 1)
        parts = labels.split(";")
        intent = parts.pop(0) if "=" not in parts[0] else "recommend"
        target = {"intent": intent}
        for part in parts:
            key, value = part.split("=", 1)
            if key == "players":
                target[key] = []
                for name in value.split(","):
                    player = dict(zip(("name", "club"), name.split("@", 1)))
                    target[key].append(player)
            elif key == "clarify":
                target[key] = value
            elif key in ("attributes", "play_styles", "tactical_role", "pref_foot"):
                field = "foot" if key == "pref_foot" else key
                target.setdefault("preferences", {})[field] = (None if value == "null" else value.split(",") if key in ("attributes", "play_styles") else value)
            else:
                target.setdefault("filters", {})[key] = None if value == "null" else int(value) if value.isdigit() else value
        history = []
        if intent == "refine":
            previous = HISTORIES[prefix][len(rows) - (80 if prefix == "HD" else 40)]
            prior = build_questions(previous, prefix)[0]
            history = [{"role": "user", "content": prior["user"]},
                       {"role": "assistant", "content": prior["target_json"]}]
        rows.append({"id": f"{prefix}{len(rows)+1:03}", "user": question, "history_json": json.dumps(history, ensure_ascii=False),
                     "target_json": CriteriaRequest.model_validate(target).model_dump_json(exclude_unset=True),
                     "source": "ai_assisted_separate_questions", "review_status": "proposed_ai", "reviewed_by": ""})
    return rows


if __name__ == "__main__":
    directory = Path("data/training/extraction")
    for text, prefix, filename in [(DEVELOPMENT, "HD", "hybrid_development.tsv"), (TEST, "HT", "hybrid_test.tsv")]:
        rows = build_questions(text, prefix)
        with (directory / filename).open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        print(filename, len(rows))
