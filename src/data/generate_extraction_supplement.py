"""Prepare independently worded provisional extraction examples."""

import csv
import json
from pathlib import Path
from typing import get_args

from src.criteria_schema import Attribute, CriteriaRequest


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/training/extraction/supplement_v2.tsv"
VALIDATION_OUTPUT = ROOT / "data/training/extraction/validation_attributes_v2.tsv"

#each row contains attributes, strict filters, natural coach wording
TRAIN = """PAC|{"position":"CM","max_age":24}|Au milieu, je cherche un joueur de 24 ans maximum, avec une bonne note de vitesse globale.
PAC|{"position":"LW","max_budget_eur":36000000}|36 M€ à disposition. Je veux un ailier gauche bien noté en vitesse dans l'ensemble.
PAC|{"position":"RB","min_age":20,"max_age":28}|Entre 20 et 28 ans, un arrière droit qui se distingue par une évaluation générale de vitesse élevée.
PAC|{"position":"ST"}|Une pointe avec une bonne vitesse globale, voilà ce qu'il nous manque.
SHO|{"position":"ST","max_budget_eur":42000000}|Notre avant-centre doit avoir un bon niveau général de tir ; on ne pourra pas dépasser 42 millions.
SHO|{"position":"CAM"}|Tu peux me proposer un milieu offensif doté d'une excellente note globale de tir ?
SHO|{"position":"RW","min_age":23}|Cherche sur le côté droit de l'attaque un joueur d'au moins 23 ans. Je privilégie sa qualité de tir dans son ensemble.
SHO|{}|Priorité à la note générale de tir pour ce recrutement.
PAS|{"position":"CM","max_budget_eur":33000000}|J'ai 33 millions pour étoffer l'entrejeu. Trouve-moi un milieu central bon dans la passe en général.
PAS|{"position":"CB"}|Un central qui possède une note globale de passe élevée, ça existe dans notre base ?
PAS|{"position":"CAM","max_age":27}|Pour le poste de milieu offensif, donne-moi des joueurs jusqu'à 27 ans avec une très bonne évaluation générale des passes.
PAS|{"position":"LB","min_age":19,"max_age":25}|Il nous faut un arrière gauche entre 19 et 25 ans ; sa qualité de passe dans l'ensemble sera déterminante.
DRI|{"position":"LW"}|Je voudrais remplacer mon ailier gauche par un joueur dont la note globale de dribble est élevée.
DRI|{"position":"CAM","max_budget_eur":26000000}|Avec 26 M€ maximum, quels milieux offensifs sont les mieux évalués en dribble dans l'ensemble ?
DRI|{"position":"RM","max_age":29}|Milieu droit, pas plus de 29 ans, bonne note générale de dribble.
DRI|{"position":"ST"}|Pour la pointe, mon souhait est une excellente évaluation globale du dribble.
DEF|{"position":"CB","min_age":25}|Il me faut un défenseur central expérimenté, au moins 25 ans. Je regarde surtout sa note générale de défense.
DEF|{"position":"CDM","max_budget_eur":17000000}|Le milieu défensif coûte au plus 17 millions. Sa qualité défensive globale est prioritaire.
DEF|{"position":"RB"}|Quels arrières droits ont un bon niveau défensif dans l'ensemble ?
DEF|{"position":"CM","max_age":23}|Pour le milieu central, je veux un joueur de moins de 24 ans avec une excellente note globale de défense.
PHY|{"position":"ST"}|Recherche une pointe avec une note physique globale bien au-dessus du lot.
PHY|{"position":"CDM","max_budget_eur":11500000}|Budget bloqué à 11,5 millions : un milieu défensif avec une bonne évaluation générale du physique.
PHY|{"position":"CB","min_age":24,"max_age":31}|Dans la charnière je veux un joueur de 24 à 31 ans dont le physique est bien noté globalement.
PHY|{"position":"RM"}|Mon milieu droit doit surtout avoir un bon niveau physique général.
Acceleration|{"position":"LW","max_age":21}|À gauche de l'attaque, trouve un jeune de 21 ans au plus capable de jaillir dès les premiers mètres.
Acceleration|{"position":"ST","max_budget_eur":5000000}|Cinq millions, pas plus. Je cherche un buteur avec un démarrage explosif.
Acceleration|{"position":"RB"}|Les premiers appuis de mon futur arrière droit doivent être très rapides.
Acceleration|{"position":"CM","min_age":20}|Recrute un milieu central d'au moins 20 ans qui sait accélérer immédiatement.
Sprint Speed|{"position":"CB"}|Nous jouons loin de nos cages ; pour le central, je privilégie la vitesse maximale en sprint une fois lancé.
Sprint Speed|{"position":"RW","max_budget_eur":54000000}|J'ai une enveloppe de 54 millions pour un ailier droit. Il lui faut surtout une grosse vitesse de pointe.
Sprint Speed|{"position":"LB","max_age":26}|Repère un arrière gauche jusqu'à 26 ans, très rapide sur une longue course.
Sprint Speed|{}|Propose un profil qui atteint une très grande vitesse une fois en sprint.
Positioning|{"position":"ST","max_age":28}|Je veux un neuf de 28 ans maximum qui se place bien offensivement avant les occasions.
Positioning|{"position":"CAM"}|Pour notre milieu offensif, je regarde d'abord la qualité de son placement offensif près du but.
Positioning|{"position":"LW","max_budget_eur":19000000}|19 M€ au plus : un ailier gauche qui sait se placer au bon endroit devant le but.
Positioning|{"position":"RW"}|Un ailier droit avec un bon sens du placement offensif dans la surface.
Finishing|{"position":"ST","min_age":22,"max_age":30}|Cherche-moi une pointe de 22 à 30 ans qui convertit proprement les occasions.
Finishing|{"position":"RW"}|Je veux un ailier droit capable de conclure avec efficacité quand il arrive face au gardien.
Finishing|{"position":"CAM","max_budget_eur":31500000}|Ne dépasse pas 31,5 M€ pour le milieu offensif. Une finition précise serait un vrai plus.
Finishing|{"position":"LW","foot":"Right"}|Un ailier gauche obligatoirement droitier, bon dans le dernier geste.
Shot Power|{"position":"CM"}|Au milieu, je cherche quelqu'un qui frappe avec beaucoup de puissance.
Shot Power|{"position":"ST","max_age":25}|Un avant-centre de 25 ans au plus, capable d'envoyer des tirs très puissants.
Shot Power|{"position":"CAM","max_budget_eur":12500000}|Pas plus de 12,5 millions pour un milieu offensif dont la puissance de frappe est élevée.
Shot Power|{}|Il me faut un joueur qui met vraiment de la force dans ses tirs.
Long Shots|{"position":"CAM","max_age":24}|Mon milieu offensif doit être efficace sur les tirs de loin ; il doit avoir moins de 25 ans.
Long Shots|{"position":"CM"}|Un milieu central qui menace le but avec des frappes depuis l'extérieur de la surface.
Long Shots|{"position":"RW","max_budget_eur":28000000}|Sur l'aile droite, 28 M€ maximum. Je cherche surtout un bon tireur de loin.
Long Shots|{"position":"CDM"}|Un milieu défensif capable de réussir ses frappes lointaines.
Volleys|{"position":"ST"}|La pointe doit bien reprendre les ballons de volée, sans attendre qu'ils touchent le sol.
Volleys|{"position":"LW","max_budget_eur":9000000}|Dans un budget de 9 millions, déniche un ailier gauche très à l'aise sur les reprises de volée.
Volleys|{"position":"CAM","min_age":21}|Milieu offensif d'au moins 21 ans, avec une bonne technique de tir en volée.
Volleys|{"position":"RW","max_age":30}|J'aimerais un ailier droit de 30 ans maximum particulièrement doué pour les volées.
Penalties|{"position":"ST","min_age":27}|On manque d'un spécialiste du penalty. Cherche un avant-centre d'au moins 27 ans.
Penalties|{"position":"CM"}|Notre futur milieu central devrait être fiable au point de penalty.
Penalties|{"position":"CAM","max_budget_eur":22500000}|Pour 22,5 millions d'euros au maximum, je veux un milieu offensif qui transforme bien ses penalties.
Penalties|{}|Trouve un joueur avec une très bonne note de penalty ; le poste est libre.
Vision|{"position":"CDM"}|Notre milieu défensif doit savoir repérer très vite les ouvertures de passe.
Vision|{"position":"CAM","max_age":22}|Je cherche un milieu offensif de 22 ans maximum qui lit très bien les solutions de passe.
Vision|{"position":"CM","max_budget_eur":47500000}|47,5 M€ : pour notre milieu central, la vision du jeu est le critère technique prioritaire.
Vision|{"position":"LM"}|Un milieu gauche avec une grande vision du jeu pour détecter les appels de ses partenaires.
Crossing|{"position":"LB","max_budget_eur":8000000}|Avec seulement 8 M€, trouve un arrière gauche qui centre avec précision.
Crossing|{"position":"RW"}|Il nous faut un ailier droit capable d'adresser de bons centres vers la surface.
Crossing|{"position":"RM","min_age":20,"max_age":32}|Côté droit du milieu, entre 20 et 32 ans ; j'attends des centres précis.
Crossing|{"position":"RB","foot":"Right"}|Un arrière droit obligatoirement droitier qui excelle dans les centres.
Free Kick Accuracy|{"position":"CAM","max_budget_eur":38000000}|Recherche un milieu offensif, 38 M€ maximum, qui cadre avec précision ses coups francs directs.
Free Kick Accuracy|{"position":"CM"}|Mon futur milieu central devra être bon dans l'exécution des coups francs.
Free Kick Accuracy|{"position":"LW","max_age":28}|Ailier gauche jusqu'à 28 ans ; je regarde sa précision sur coup franc.
Free Kick Accuracy|{}|Priorité à la précision des coups francs pour le prochain recrutement.
Short Passing|{"position":"CM","min_age":23}|Pour les circuits de balle, il me faut un milieu central d'au moins 23 ans précis dans les passes courtes.
Short Passing|{"position":"CB"}|Un central qui sécurise la relance par des petites passes précises.
Short Passing|{"position":"CDM","max_budget_eur":14000000}|14 M€ au plus pour le milieu défensif, avec une excellente qualité de passe courte.
Short Passing|{"position":"CAM","max_age":21}|Notre milieu offensif de moins de 22 ans doit être particulièrement précis sur les transmissions courtes.
Long Passing|{"position":"CB","max_budget_eur":62000000}|Je peux mettre jusqu'à 62 millions sur un central qui trouve ses partenaires avec précision à longue distance.
Long Passing|{"position":"CDM","min_age":24}|Un milieu défensif d'au moins 24 ans particulièrement bon sur les longues passes.
Long Passing|{"position":"RB"}|Un arrière droit qui possède un très bon jeu de passe long.
Long Passing|{"position":"CM"}|Pour le milieu central, priorité aux passes longues précises.
Curve|{"position":"LM","max_age":27}|Milieu gauche jusqu'à 27 ans, avec beaucoup d'effet donné au ballon.
Curve|{"position":"RW","max_budget_eur":29000000}|29 M€ maximum pour un ailier droit qui maîtrise les trajectoires courbes.
Curve|{"position":"CAM"}|Au milieu offensif, je privilégie la capacité à enrouler le ballon et à lui donner de l'effet.
Curve|{"position":"LB"}|Un arrière gauche qui sait imprimer une courbe marquée à ses ballons.
Dribbling|{"position":"LW","max_age":23}|Je veux un ailier gauche de 23 ans au plus capable d'éliminer son vis-à-vis avec le dribble.
Dribbling|{"position":"ST"}|La pointe doit pouvoir passer le défenseur en dribblant, balle au pied.
Dribbling|{"position":"CAM","max_budget_eur":23500000}|Avec 23,5 millions maximum, cherche un milieu offensif efficace dans les dribbles en un contre un.
Dribbling|{"position":"RM"}|Un milieu droit qui sait éliminer son adversaire par le dribble.
Agility|{"position":"CM"}|Pour le milieu central, je privilégie les joueurs qui changent vite de direction grâce à leur agilité.
Agility|{"position":"RW","max_budget_eur":16000000}|16 millions au plus : un ailier droit très agile quand il faut changer brusquement d'appui.
Agility|{"position":"CB","min_age":21,"max_age":27}|Un défenseur central de 21 à 27 ans agile dans les changements rapides de direction et d'appui.
Agility|{"position":"ST"}|Notre futur neuf doit pouvoir changer de direction avec aisance.
Balance|{"position":"ST","max_age":26}|Je regarde une pointe de 26 ans maximum qui conserve un excellent équilibre corporel.
Balance|{"position":"CM"}|Au milieu, trouve un joueur stable sur ses appuis lorsqu'il change d'appui.
Balance|{"position":"LB","max_budget_eur":13500000}|13,5 M€ au plus pour un latéral gauche doté d'un bon équilibre sur ses appuis.
Balance|{"position":"RW"}|Un ailier droit qui conserve son équilibre lorsque son corps est désaxé.
Reactions|{"position":"CB"}|Dans la charnière, je veux un joueur qui réagit instantanément lorsque le ballon dévie.
Reactions|{"position":"ST","max_budget_eur":39000000}|39 millions maximum ; pour l'avant-centre, je regarde la rapidité de réaction aux situations soudaines.
Reactions|{"position":"CDM","max_age":28}|Milieu défensif de 28 ans au plus, particulièrement réactif aux événements imprévus du jeu.
Reactions|{"position":"CAM"}|Un milieu offensif qui a une excellente vitesse de réaction quand la situation change.
Ball Control|{"position":"CM","max_budget_eur":21000000}|21 M€ maximum pour un milieu central dont le premier contrôle est très sûr.
Ball Control|{"position":"ST"}|J'ai besoin d'une pointe qui maîtrise parfaitement le ballon à la réception.
Ball Control|{"position":"RW","min_age":18,"max_age":24}|Recrute un ailier droit entre 18 et 24 ans avec une très bonne qualité de contrôle.
Ball Control|{"position":"CB"}|Un central avec un toucher de balle sûr sur son premier contrôle.
Composure|{"position":"ST","min_age":26}|Notre buteur doit avoir au moins 26 ans et garder son sang-froid dans les moments importants.
Composure|{"position":"CB"}|Dans la défense, il nous faut un central serein sous la pression.
Composure|{"position":"CAM","max_budget_eur":26500000}|26,5 M€ à dépenser au maximum pour un milieu offensif qui conserve toute sa lucidité sous pression.
Composure|{"position":"CDM"}|Un milieu défensif qui ne perd pas son calme quand les adversaires pressent.
Interceptions|{"position":"CDM","max_age":26}|Recherche un milieu défensif jusqu'à 26 ans qui coupe très bien les trajectoires de passe.
Interceptions|{"position":"CB","max_budget_eur":17500000}|Je ne peux dépasser 17,5 M€ pour un central très bon dans les interceptions.
Interceptions|{"position":"CM"}|Un milieu central qui intercepte régulièrement les transmissions adverses.
Interceptions|{"position":"LB","min_age":22}|Pour notre arrière gauche, âge minimum 22 ans ; je veux surtout de bonnes interceptions.
Heading Accuracy|{"position":"ST","max_budget_eur":41000000}|41 M€ maximum pour un buteur capable de diriger très précisément ses ballons de la tête.
Heading Accuracy|{"position":"CB"}|Mon défenseur central doit avoir une très bonne précision du jeu de tête.
Heading Accuracy|{"position":"CDM","max_age":30}|Un milieu défensif jusqu'à 30 ans avec des têtes bien dirigées.
Heading Accuracy|{"position":"RW"}|Un ailier droit qui place précisément ses reprises de la tête.
Def Awareness|{"position":"CB","max_age":31}|Je veux un central de 31 ans au plus, excellent dans le placement défensif.
Def Awareness|{"position":"CDM"}|Devant la défense, il nous faut un milieu qui sait où se placer pour bien marquer sans ballon.
Def Awareness|{"position":"RB","max_budget_eur":7000000}|7 M€ à disposition : un arrière droit très conscient des espaces qu'il doit défendre.
Def Awareness|{"position":"LB"}|Cherche un arrière gauche avec une excellente lecture de son propre placement défensif.
Standing Tackle|{"position":"CB","min_age":23}|Dans la charnière, je veux un joueur d'au moins 23 ans très précis sur les tacles debout.
Standing Tackle|{"position":"RB","max_budget_eur":15000000}|Pas plus de 15 millions pour un arrière droit qui récupère très bien le ballon par des tacles debout.
Standing Tackle|{"position":"CDM"}|Un milieu défensif capable de tacler proprement sans se jeter au sol.
Standing Tackle|{"position":"LB","max_age":24}|Un latéral gauche de 24 ans maximum avec une excellente technique de tacle debout.
Sliding Tackle|{"position":"RB"}|Mon arrière droit doit parfaitement maîtriser les interventions en tacle glissé.
Sliding Tackle|{"position":"CB","max_budget_eur":24500000}|24,5 M€ au plus pour renforcer la charnière avec un spécialiste du tacle glissé.
Sliding Tackle|{"position":"LB","min_age":19,"max_age":25}|À gauche derrière, 19 à 25 ans, bonne technique de tacle glissé au sol.
Sliding Tackle|{"position":"CDM"}|Un milieu défensif sachant intervenir proprement par des tacles glissés.
Jumping|{"position":"ST","max_age":29}|Cherche une pointe de 29 ans au plus capable de s'élever très haut.
Jumping|{"position":"CB","max_budget_eur":35500000}|35,5 millions maximum pour un central doté d'une très grande détente verticale.
Jumping|{"position":"CDM"}|Je veux un milieu défensif avec une excellente hauteur de saut.
Jumping|{"position":"CM"}|Un milieu central qui saute particulièrement haut.
Stamina|{"position":"LB","max_age":25}|Notre arrière gauche doit avoir 25 ans maximum et tenir ses efforts tout le match.
Stamina|{"position":"CM"}|Il nous faut un milieu central très endurant.
Stamina|{"position":"RW","max_budget_eur":17000000}|17 M€ au maximum pour un ailier droit qui résiste très bien à la fatigue.
Stamina|{"position":"RM","min_age":21}|Recherche un milieu droit de 21 ans au moins, avec une endurance élevée sur la durée.
Strength|{"position":"ST","foot":"Left"}|Je veux un buteur obligatoirement gaucher qui résiste aux contacts grâce à sa force physique.
Strength|{"position":"CB","max_budget_eur":48000000}|48 millions maximum dans un défenseur central doté d'une très grande force physique.
Strength|{"position":"CDM","max_age":27}|Un milieu défensif jusqu'à 27 ans avec beaucoup de force dans les contacts.
Strength|{"position":"LM"}|À gauche du milieu, quelqu'un qui se distingue par sa puissance musculaire.
Aggression|{"position":"CDM"}|Notre prochain milieu défensif doit avoir une forte agressivité dans les duels.
Aggression|{"position":"CB","min_age":24,"max_age":33}|Central entre 24 et 33 ans, avec de l'agressivité au moment de contester le ballon.
Aggression|{"position":"ST","max_budget_eur":37000000}|37 M€ maximum ; je veux une pointe très combative au contact.
Aggression|{"position":"RB"}|Cherche un arrière droit qui se montre particulièrement agressif dans ses duels.
GK Diving|{"position":"GK","max_age":28}|Un gardien de 28 ans au plus qui plonge particulièrement bien pour aller chercher les tirs.
GK Diving|{"position":"GK","max_budget_eur":6250000}|6,25 millions maximum pour un portier doté d'une excellente qualité de plongeon.
GK Diving|{"position":"GK"}|Pour les cages, je privilégie la capacité à se détendre en plongeant sur le côté.
GK Diving|{"position":"GK","min_age":22}|Gardien d'au moins 22 ans, avec de très bons plongeons.
GK Handling|{"position":"GK"}|Je veux un gardien qui capte les tirs dans ses mains sans relâcher le ballon.
GK Handling|{"position":"GK","max_budget_eur":15500000}|Dans une enveloppe de 15,5 millions, cherche un portier excellent dans les prises de balle.
GK Handling|{"position":"GK","max_age":24}|Il nous faut un gardien de 24 ans maximum avec une prise de balle très sûre.
GK Handling|{"position":"GK","min_age":25,"max_age":34}|Entre 25 et 34 ans, un gardien qui maîtrise très bien ses prises de balle.
GK Kicking|{"position":"GK","max_budget_eur":27000000}|27 M€ au plus pour un gardien précis dans ses dégagements au pied.
GK Kicking|{"position":"GK","min_age":19}|Un portier d'au moins 19 ans avec une excellente qualité de dégagement au pied.
GK Kicking|{"position":"GK"}|Nous repartons souvent depuis les cages. Le gardien doit savoir effectuer des relances longues précises au pied.
GK Kicking|{"position":"GK","max_age":26}|Gardien jusqu'à 26 ans ; je regarde la qualité de ses dégagements au pied.
GK Positioning|{"position":"GK","min_age":25}|Je veux un gardien d'au moins 25 ans qui se positionne très bien pour réduire les angles de tir.
GK Positioning|{"position":"GK"}|Pour notre portier, priorité à son bon placement dans les cages face au tireur.
GK Positioning|{"position":"GK","max_budget_eur":13500000}|13,5 M€ maximum pour un gardien particulièrement bien placé dans son but.
GK Positioning|{"position":"GK","max_age":23}|Cherche un portier de moins de 24 ans avec une excellente note de placement de gardien.
GK Reflexes|{"position":"GK","max_budget_eur":31000000}|31 M€ au maximum : un gardien doté de réflexes très rapides sur les tirs à bout portant.
GK Reflexes|{"position":"GK"}|Le futur portier doit avant tout faire d'excellents arrêts réflexes.
GK Reflexes|{"position":"GK","min_age":20,"max_age":28}|Entre 20 et 28 ans, un gardien particulièrement fort sur les arrêts réflexes.
GK Reflexes|{"position":"GK","max_age":32}|Gardien de 32 ans au plus ; je privilégie ses réflexes face aux frappes.
Positioning;Finishing|{"position":"ST","max_budget_eur":70000000}|J'ai 70 M€ pour une pointe. Je veux quelqu'un qui sait se placer dans la surface et conclure les occasions.
Acceleration;Sprint Speed|{"position":"LW","min_age":19}|À gauche de l'attaque, à partir de 19 ans, un joueur explosif au démarrage puis très rapide en vitesse de pointe.
Dribbling;Ball Control|{"position":"RW","max_age":26}|Un ailier droit jusqu'à 26 ans, capable de battre son adversaire balle au pied et de réussir son premier contrôle.
Short Passing;Long Passing|{"position":"CM"}|Il me faut un milieu central précis aussi bien dans les passes courtes que dans les longues.
Vision;PAS|{"position":"CAM","max_budget_eur":44000000}|44 M€ maximum pour le milieu offensif. Bonne vision du jeu et note globale de passe élevée.
Heading Accuracy;Jumping|{"position":"CB"}|Dans la charnière, priorité à la précision des têtes et à la détente verticale.
Interceptions;Def Awareness|{"position":"CDM","min_age":23,"max_age":30}|Un milieu défensif de 23 à 30 ans qui intercepte très bien les passes et se place bien défensivement.
Standing Tackle;Sliding Tackle|{"position":"RB","max_budget_eur":11000000}|11 millions maximum pour un arrière droit capable de réussir ses tacles debout comme glissés.
Strength;Composure|{"position":"ST","min_age":24}|Un avant-centre au moins âgé de 24 ans avec une grosse force physique et du sang-froid.
Crossing;Stamina|{"position":"LB"}|Sur le couloir gauche de la défense, je veux des centres précis et un joueur très endurant.
Long Shots;Shot Power|{"position":"CAM","max_age":29}|Milieu offensif de 29 ans maximum, efficace sur les tirs lointains et très puissant dans ses frappes.
GK Reflexes;GK Handling|{"position":"GK","max_budget_eur":22000000}|22 M€ maximum pour les cages. Le gardien doit avoir d'excellents réflexes et bien capter les tirs.
GK Diving;GK Positioning|{"position":"GK"}|Je cherche un portier excellent dans ses plongeons et son placement dans le but.
GK Kicking;GK Handling|{"position":"GK","min_age":24}|Un gardien d'au moins 24 ans avec des dégagements au pied précis et des prises de balle sûres.
Balance;Agility|{"position":"CM","max_budget_eur":18400000}|18,4 M€ au maximum pour un milieu central qui garde son équilibre et change de direction avec agilité.
Curve;Crossing|{"position":"LM"}|Milieu gauche avec beaucoup d'effet dans le ballon et de bonnes qualités de centre.
Volleys;Penalties|{"position":"ST","max_age":32}|Un neuf jusqu'à 32 ans, très bon dans les reprises de volée et les penalties.
Free Kick Accuracy;Curve|{"position":"CAM"}|Le milieu offensif doit être précis sur coup franc et savoir donner de l'effet au ballon.
DEF;Aggression|{"position":"CB","max_budget_eur":23000000}|23 M€ au plus pour un central avec une note globale de défense élevée et beaucoup d'agressivité dans les duels.
Reactions;Composure|{"position":"CDM"}|Un milieu défensif qui réagit rapidement quand le jeu change et garde son sang-froid."""

CLARIFICATIONS = [
    ("Je veux recruter, mais je n'arrive pas à décider quelle ligne renforcer.", {}, "filters.position"),
    ("Tu peux chercher quelqu'un ? J'hésite vraiment entre un central et un arrière droit.", {}, "filters.position"),
    ("Je manque d'un attaquant ; je ne sais toujours pas si je dois viser une pointe ou un ailier.", {}, "filters.position"),
    ("Avant de chercher un joueur, il me faut décider de quel poste j'ai besoin.", {}, "filters.position"),
    ("Central. Il y a un plafond financier obligatoire mais la direction ne m'a pas encore donné le montant.", {"position": "CB"}, "filters.max_budget_eur"),
    ("On veut concurrencer notre gardien. Je dois préciser le budget maximum avant la recherche.", {"position": "GK"}, "filters.max_budget_eur"),
    ("Notre enveloppe est très serrée, mais je ne connais pas encore le plafond exact pour cet ailier gauche.", {"position": "LW"}, "filters.max_budget_eur"),
    ("Milieu offensif, avec un budget maximum encore à fixer.", {"position": "CAM"}, "filters.max_budget_eur"),
    ("Je veux un arrière gauche jeune. Nous devons encore définir l'âge limite.", {"position": "LB"}, "filters.max_age"),
    ("Milieu défensif. J'hésite encore sur l'âge maximal à retenir.", {"position": "CDM"}, "filters.max_age"),
    ("On souhaite un ailier droit assez expérimenté ; je n'ai pas décidé de son âge minimum.", {"position": "RW"}, "filters.min_age"),
    ("Pour le défenseur central, un pied fort est imposé. La direction doit me dire lequel.", {"position": "CB"}, "filters.foot"),
    ("Je ne sais pas encore si l'arrière droit doit obligatoirement être gaucher ou droitier.", {"position": "RB"}, "filters.foot"),
    ("On recrute une pointe dans un championnat imposé. Je n'ai pas encore son nom.", {"position": "ST"}, "filters.league"),
    ("Milieu central à chercher exclusivement dans une ligue ; je dois te préciser laquelle.", {"position": "CM"}, "filters.league"),
    ("Le gardien doit venir d'un club particulier, je dois confirmer ce club.", {"position": "GK"}, "filters.club"),
    ("Pour l'ailier gauche j'aimerais imposer une préférence technique, mais je dois choisir laquelle.", {"position": "LW"}, "preferences.attributes"),
    ("Je veux un milieu offensif. J'hésite entre privilégier sa vision ou sa finition ; demande-moi laquelle.", {"position": "CAM"}, "preferences.attributes"),
    ("Un avant-centre avec un PlayStyle souhaité, dont je dois retrouver le nom.", {"position": "ST"}, "preferences.play_styles"),
    ("Il nous faut un milieu défensif mais nous hésitons encore sur le rôle tactique qu'il devra assurer.", {"position": "CDM"}, "preferences.tactical_role"),
]

#one new validation question per rating, written separately from training
VALIDATION = """PAC|{"position":"RB","max_budget_eur":13000000}|J'ai 13 M€ pour l'arrière droit. Classe les profils selon leur évaluation d'ensemble en vitesse.
SHO|{"position":"ST","max_age":31}|Dans notre attaque, un neuf jusqu'à 31 ans avec une bonne note de tir tous types confondus.
PAS|{"position":"CDM"}|Pour le milieu défensif, j'accorde la priorité à l'évaluation globale de toutes ses passes, quelle que soit la distance.
DRI|{"position":"CAM","max_budget_eur":34000000}|Trouve un milieu offensif à 34 M€ au plus. Je privilégie sa note d'ensemble en dribble.
DEF|{"position":"LB"}|Pour l'arrière gauche, je veux comparer avant tout les notes générales de défense.
PHY|{"position":"CM","min_age":22}|Milieu central de 22 ans au moins dont l'évaluation générale du physique est excellente.
Acceleration|{"position":"RW"}|Sur notre aile droite, il faut un joueur qui prend aussitôt sa vitesse au départ de la course.
Sprint Speed|{"position":"ST","max_budget_eur":56000000}|56 millions maximum : je recherche une pointe très rapide à pleine vitesse sur les sprints.
Positioning|{"position":"ST"}|Pour le buteur, la priorité est d'anticiper l'endroit où se placer en attaque pour recevoir devant le but.
Finishing|{"position":"LW","max_age":24}|Un ailier gauche de 24 ans maximum avec une aptitude à transformer les occasions déjà créées.
Shot Power|{"position":"CAM"}|Pour mon milieu offensif, cherche un profil qui donne une grande puissance au ballon lorsqu'il tire.
Long Shots|{"position":"CM","max_budget_eur":27000000}|27 M€ pour le milieu central ; j'apprécie celui qui peut cadrer ses frappes depuis loin du but.
Volleys|{"position":"ST"}|Quelles pointes ont une bonne qualité de frappe lorsque le ballon arrive en l'air et qu'elles le reprennent directement de volée ?
Penalties|{"position":"CAM","min_age":25}|Milieu offensif à partir de 25 ans qui réussit régulièrement ses penalties.
Vision|{"position":"CM"}|Je cherche un milieu central capable de voir les solutions de passe avant ses partenaires.
Crossing|{"position":"LB","max_budget_eur":21000000}|Pour mon latéral gauche, jusqu'à 21 M€, privilégie la précision des ballons centrés depuis le côté.
Free Kick Accuracy|{"position":"RW"}|Notre ailier droit doit avoir une haute précision lorsqu'il tire directement les coups francs.
Short Passing|{"position":"CDM","max_age":28}|Milieu défensif de 28 ans au plus qui joue avec précision sur les petites distances de passe.
Long Passing|{"position":"CM"}|Je veux un milieu central capable de transmettre avec précision le ballon à un partenaire éloigné.
Curve|{"position":"RW"}|Un ailier droit qui imprime facilement de la rotation et de l'effet au ballon pour modifier sa trajectoire.
Dribbling|{"position":"LW","max_budget_eur":44000000}|44 M€ pour un ailier gauche, je veux surtout sa capacité à franchir un adversaire grâce à ses dribbles.
Agility|{"position":"CAM"}|Un milieu offensif dont les changements d'appui et de direction sont particulièrement agiles.
Balance|{"position":"ST"}|Que pourrais-tu proposer comme buteur capable de garder son équilibre corporel après un mouvement ?
Reactions|{"position":"CDM","max_age":24}|Un milieu défensif jusqu'à 24 ans qui répond extrêmement vite aux changements imprévus d'une action.
Ball Control|{"position":"LM"}|Dans le milieu gauche, je privilégie la qualité du toucher à la réception et du premier contrôle.
Composure|{"position":"CB"}|Je souhaite un central qui garde sa maîtrise et son calme lorsque plusieurs adversaires le pressent.
Interceptions|{"position":"RB","max_budget_eur":12000000}|12 millions maximum pour un arrière droit doué pour intercepter les ballons destinés aux adversaires.
Heading Accuracy|{"position":"ST"}|Il me faut une pointe qui envoie ses têtes avec une grande précision là où elle le souhaite.
Def Awareness|{"position":"CB","max_age":29}|Un central de 29 ans au plus sachant occuper le bon espace défensivement, notamment pour le marquage.
Standing Tackle|{"position":"CDM"}|Recherche un milieu défensif qui réussit les interventions par lesquelles il tacle en restant debout.
Sliding Tackle|{"position":"LB"}|Le latéral gauche doit être très précis quand il récupère par un tacle en glissant au sol.
Jumping|{"position":"CB","max_budget_eur":50000000}|50 M€ au plus pour un central, je privilégie la hauteur qu'il peut atteindre en sautant.
Stamina|{"position":"CM"}|Il nous faut un milieu central qui garde suffisamment de réserves pour répéter les efforts jusque tard dans le match.
Strength|{"position":"ST"}|Notre avant-centre doit pouvoir tenir les contacts avec une importante force physique.
Aggression|{"position":"CDM","min_age":21}|À partir de 21 ans, un milieu défensif dont l'agressivité dans le duel est élevée.
GK Diving|{"position":"GK"}|Le gardien que je recherche doit pouvoir se détendre efficacement sur le côté lorsqu'il plonge.
GK Handling|{"position":"GK","max_budget_eur":8000000}|8 millions pour un gardien. Je veux des prises de balle sûres, qu'il retienne bien les tirs dans ses mains.
GK Kicking|{"position":"GK","max_age":30}|Un gardien de 30 ans au plus qui sait dégager le ballon au pied avec précision.
GK Positioning|{"position":"GK"}|Recommande un portier qui sait se placer dans son but par rapport à la position du tireur.
GK Reflexes|{"position":"GK"}|Pour remplacer notre gardien, je regarde prioritairement les réflexes sur les arrêts de proximité."""


def build_rows(validation=False):
    rows = []

    def add(question, target):
        validated = CriteriaRequest.model_validate(target)
        prefix = "VALA" if validation else "SUP"
        rows.append({
            "id": f"{prefix}{len(rows) + 1:03d}", "user": question,
            "target_json": validated.model_dump_json(exclude_unset=True),
            "source": "ai_assisted_curated_validation" if validation else "ai_assisted_curated_train",
            "review_status": "proposed_ai", "reviewed_by": "",
        })

    for line in (VALIDATION if validation else TRAIN).splitlines():
        attributes, filters_json, question = line.split("|", maxsplit=2)
        filters = json.loads(filters_json)
        target = {"intent": "recommend"}
        if filters:
            target["filters"] = filters
        target["preferences"] = {"attributes": attributes.split(";")}
        add(question, target)

    if not validation:
        for question, filters, field in CLARIFICATIONS:
            target = {"intent": "recommend"}
            if filters:
                target["filters"] = filters
            target["clarify"] = field
            add(question, target)
    return rows


def write_rows(path, rows):
    if path.exists():
        raise FileExistsError("Keep the existing review decisions.")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    for path, validation, count in [(OUTPUT, False, 200), (VALIDATION_OUTPUT, True, 40)]:
        rows = build_rows(validation)
        assert len(rows) == count and len({row["user"] for row in rows}) == count
        observed = {label for row in rows for label in json.loads(row["target_json"]).get("preferences", {}).get("attributes", [])}
        assert observed == set(get_args(Attribute))
        write_rows(path, rows)
        print(len(rows), path)
