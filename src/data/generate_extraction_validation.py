"""Build our isolated validation candidates from catalogue samples and fresh wording banks."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from src.criteria_schema import CriteriaRequest, ClarificationNeeded, load_catalogue, update_search, validate_catalogue


ROOT = Path(__file__).resolve().parents[2]
SEED = 15421
SCRIPT = "src/data/generate_extraction_validation.py"

#these french scenario roots were written by codex in an isolated validation context
RECOMMEND = [
    "Pour préparer le mercato, établis une recherche : {detail}.",
    "Le titulaire va partir cet été ; son remplaçant devra être {detail}.",
    "J'ai un poste à doubler dans l'effectif : {detail}.",
    "Notre cellule de recrutement attend une première sélection : {detail}.",
    "Peux-tu ouvrir un dossier pour le profil suivant, {detail} ?",
    "Le président m'autorise à explorer cette piste : {detail}.",
    "À la reprise, il nous manquera un joueur. Je vise {detail}.",
    "Je prépare une liste de recrues pour janvier, avec ce cahier des charges : {detail}.",
    "Pour remplacer un départ en prêt, regarde du côté de ce profil : {detail}.",
    "Mon adjoint et moi avons retenu ces critères de recherche : {detail}.",
    "Dans notre prochain effectif, je veux faire une place à {detail}.",
    "On ne va traiter qu'un besoin aujourd'hui : recruter {detail}.",
    "Avant de consulter mes scouts, aide-moi à repérer {detail}.",
    "Le banc manque de solutions. Trouve-moi {detail}.",
    "Je renouvelle une partie du groupe et je commence par {detail}.",
    "Voici le portrait de la recrue que j'aimerais étudier : {detail}.",
    "Fais une première recherche, sans me promettre de transfert : {detail}.",
    "Au dernier conseil sportif, nous avons ciblé {detail}. Quelles pistes vois-tu ?",
    "L'équipe réserve ne suffit plus pour nous dépanner ; cherche {detail}.",
    "Je veux anticiper les blessures avec une recrue : {detail}.",
    "Après notre bilan d'effectif, le besoin prioritaire est clair : {detail}.",
    "Mon responsable sportif me demande un profil précis : {detail}.",
    "Pour étoffer les options de rotation, propose une recherche sur {detail}.",
    "Nous n'avons encore contacté personne ; commençons par chercher {detail}.",
]
SIMILAR = [
    "Prends {name} comme point de départ pour chercher un profil voisin{detail}.",
    "J'apprécie le profil de {name} ; qui pourrait lui ressembler{detail} ?",
    "Notre référence pour ce recrutement sera {name}. Cherche des joueurs proches{detail}.",
    "Ouvre une recherche de similarité autour de {name}{detail}.",
    "Je voudrais une alternative au profil de {name}{detail}.",
    "Pour le style de joueur, pense à {name}, puis trouve des profils comparables{detail}.",
    "La cellule vidéo me parle de {name}. Utilise-le comme référence de recherche{detail}.",
    "Peux-tu explorer les profils voisins de celui de {name}{detail} ?",
    "On cherche un joueur dans le même registre que {name}{detail}.",
    "Le profil repère de mon adjoint, c'est {name}. Propose des ressemblances{detail}.",
    "Si je te donne {name} comme modèle, quelles alternatives peux-tu chercher{detail} ?",
    "J'aimerais retrouver les caractéristiques de {name} chez d'autres joueurs{detail}.",
    "Pars du dossier de {name} et recherche des profils semblables{detail}.",
    "Pour cette fois, raisonne par proximité avec {name}{detail}.",
    "Il nous faut quelqu'un du genre de {name}{detail}. Lance la recherche.",
    "Élargis mes pistes à partir du profil de {name}{detail}.",
]
COMPARE = [
    "Mets {a} et {b} en regard pour moi.",
    "J'hésite entre {a} et {b} ; compare leurs profils.",
    "Notre réunion porte sur {a} face à {b}. Fais une comparaison.",
    "Quelles différences vois-tu entre {a} et {b} dans les données ?",
    "Prépare un comparatif de {a} avec {b}.",
    "Avant de choisir une piste, opposons les profils de {a} et {b}.",
    "Je veux examiner côte à côte {a} et {b}.",
    "La cellule a deux noms, {a} et {b}. Aide-moi à les comparer.",
    "Pour éclairer notre choix, confronte {a} à {b}.",
    "Entre {a} et {b}, montre les écarts de profil.",
    "Ouvre les deux dossiers, celui de {a} et celui de {b}, pour comparaison.",
    "Mon adjoint propose {a}, moi {b} : peux-tu faire le comparatif ?",
    "J'ai besoin d'une lecture comparée de {a} et {b}.",
    "Dans notre liste courte, il reste {a} et {b}. Comparons-les.",
    "Sans inventer de chiffres, compare {a} à {b}.",
    "Étudie les points communs et les différences de {a} et {b}.",
]
REFINE = [
    "Reprends la recherche : {detail}.", "Je corrige juste un point : {detail}.",
    "Après discussion avec le staff, {detail}.", "Gardons le dossier ouvert, mais {detail}.",
    "Pour la suite de cette recherche, {detail}.", "Un changement dans mes critères : {detail}.",
    "Je reviens sur ma demande précédente : {detail}.", "Le président a tranché : {detail}.",
    "Petite mise à jour du cahier des charges : {detail}.", "Sans repartir de zéro, {detail}.",
    "En fait, pour les mêmes pistes, {detail}.", "Révise la sélection avec ce changement : {detail}.",
    "Mon adjoint souhaite cette correction : {detail}.", "Nous ajustons le profil : {detail}.",
    "Conserve le reste de ma demande ; {detail}.", "Avant de continuer, {detail}.",
    "J'ai changé d'avis sur ce critère : {detail}.", "La réunion vient de finir ; désormais, {detail}.",
    "Une précision pour notre recherche en cours : {detail}.", "Pour resserrer nos pistes, {detail}.",
]
TACTICAL = [
    "Comment fermer l'axe quand notre premier rideau de pressing est éliminé ?",
    "Explique comment organiser une couverture derrière les latéraux qui montent.",
    "Quelle différence entre un marquage de zone et un marquage individuel sur corner ?",
    "Comment préparer la sortie de balle face à deux attaquants qui pressent ?",
    "Dans un bloc médian, quand faut-il déclencher la pression sur le porteur ?",
    "Que peut apporter un faux neuf à une équipe qui manque de présence entre les lignes ?",
    "Comment créer une supériorité au milieu avec un latéral qui rentre dans l'axe ?",
    "Pourquoi faut-il étager les milieux au lieu de les aligner sur la même ligne ?",
    "Quels repères collectifs donner pour défendre les centres en retrait ?",
    "Je voudrais mieux comprendre les courses du troisième homme.",
    "Comment conserver une menace en profondeur face à une défense très basse ?",
    "En quoi la largeur peut-elle aider à désorganiser un bloc compact ?",
    "Que doit faire notre défense lorsque le gardien adverse joue long ?",
    "Quels ajustements tactiques permettent de protéger une avance en fin de match ?",
    "Explique la différence entre contre-pressing et repli immédiat.",
    "Comment éviter que notre double pivot se fasse attirer du même côté ?",
    "Quelle organisation employer pour défendre une touche près de notre surface ?",
    "Comment coordonner les appels d'un ailier et d'un latéral dans le même couloir ?",
    "Sur une transition offensive, comment choisir entre temporiser et attaquer vite ?",
]
UNRELATED = [
    "Écris une recette de soupe aux lentilles pour quatre personnes.",
    "Peux-tu convertir ce document PDF en présentation ?",
    "Quel itinéraire choisir pour visiter Lisbonne en trois jours ?",
    "Explique la différence entre une étoile et une planète.",
    "Aide-moi à rédiger une lettre de résiliation de mon abonnement téléphonique.",
    "Compose une petite chanson pour l'anniversaire de ma sœur.",
    "Comment enlever une tache de café sur un canapé ?",
    "Je voudrais apprendre à accorder une guitare.",
    "Prépare une liste de courses pour un pique-nique végétarien.",
    "Résous l'équation 3x + 7 = 22.",
    "Raconte une histoire de dragon qui découvre la mer.",
    "Comment rempoter mon ficus sans abîmer ses racines ?",
    "Aide-moi à choisir un casque pour écouter de la musique.",
    "Traduis ma lettre de motivation en japonais.",
    "Quelle est la meilleure façon de ranger une bibliothèque ?",
    "Je voudrais un programme pour réviser mon permis de conduire.",
    "Explique les règles du jeu de go à un débutant.",
    "Dessine un logo pour une boulangerie de quartier.",
    "Comment organiser les photos de mes vacances sur mon ordinateur ?",
]
POSITIONS = dict(zip(
    ['GK','CB','LB','RB','CDM','CM','CAM','LM','RM','LW','RW','ST'],
    ['un gardien','un défenseur central','un arrière gauche','un arrière droit','un milieu défensif','un milieu axial','un milieu offensif','un milieu gauche','un milieu droit','un ailier gauche','un ailier droit','un avant-centre'],
))


def build():
    if (ROOT / "data/training/extraction/full/dataset_manifest.json").exists():
        raise RuntimeError("Our dataset is frozen; regeneration requires an explicitly versioned revision")
    rng = random.Random(SEED)
    catalogue = load_catalogue()
    position_data = pd.read_parquet(ROOT / 'data/processed/players.parquet', columns=['player_id','Position'])
    catalogue = catalogue.merge(position_data, on='player_id', validate='one_to_one')
    people = catalogue.drop_duplicates('Name', keep=False).to_dict('records')
    clubs = catalogue[['Team','League']].drop_duplicates().to_dict('records')
    rows = []
    input_hashes = {}
    for path in [ROOT / 'data/training/extraction/pilot_validation.jsonl', ROOT / 'data/training/extraction/incoming/validation_candidates.jsonl']:
        input_hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    initial = Counter(turn['target']['intent'] for row in rows for turn in row['turns'])
    assert initial == Counter(recommend=4, similar=2, compare=2, refine=3, tactical_advice=1, out_of_scope=1), initial
    initial_dialogues = len(rows)

    def add(turns, root):
        for turn in turns:
            turn['user'] = ' '.join(turn['user'].split())
        identifier = f'val-generated-{len(rows)-initial_dialogues+1:03d}'
        rows.append(dict(id=identifier, family_id=f'val-{root}', split='validation', source={
            'kind':'synthetic', 'annotation':'generated', 'provider':'Codex',
            'model':'unknown', 'seed':SEED, 'root_id':root, 'script':SCRIPT,
            'prompt_reference':'validation_generation.json#wording_method', 'review_status':'pending',
        }, turns=turns))

    #sample target values independently from the wording roots
    for i in range(56):
        position = list(POSITIONS)[i % 12]
        budget = rng.choice([500000, 2500000, 8000000, 15000000, 40000000, 75000000])
        age = rng.choice([20,22,25,28,32,35])
        filters = {'position':position, 'max_budget_eur':budget, 'max_age':age}
        detail = f'{POSITIONS[position]}, âgé de {age} ans au maximum, avec une valeur marchande estimée ne dépassant pas {budget:,} euros'.replace(',', ' ')
        preferences = {}
        if i % 4 == 0:
            club = rng.choice(clubs)
            filters.update(club=club['Team'], league=club['League'])
            detail += f", évoluant à {club['Team']} dans le championnat {club['League']}"
        elif i % 4 == 1:
            filters['foot'] = 'Left'
            detail += ', obligatoirement gaucher'
        elif i % 4 == 2:
            preferences['foot'] = 'Right'
            detail += ', de préférence droitier sans en faire une obligation'
        attribute = 'GK Reflexes' if position == 'GK' else ['Stamina','Short Passing','Acceleration','Strength'][i % 4]
        french = {'GK Reflexes':'les réflexes de gardien','Stamina':"l'endurance",'Short Passing':'les passes courtes','Acceleration':"l'accélération",'Strength':'la force'}
        preferences['attributes'] = [attribute]
        detail += f" ; privilégie {french[attribute]}"
        if i == 0:
            filters['min_age'] = 18
            detail += ', et âgé de 18 ans au moins'
        target = dict(intent='recommend', filters=filters, preferences=preferences)
        turns = [dict(user=RECOMMEND[i % len(RECOMMEND)].format(detail=detail), target=target)]
        if i < 55:
            changes = [
                ("supprime la limite de budget", {'intent':'refine','filters':{'max_budget_eur':None}}),
                ("remplace mes préférences de notes par la qualité de passe globale", {'intent':'refine','preferences':{'attributes':['PAS']}}),
                ("fixe maintenant l'âge maximal à 30 ans", {'intent':'refine','filters':{'max_age':30}}),
            ]
            if i == 0:
                changes[0] = ("descends l'âge maximal à 16 ans, mais je n'ai pas décidé quoi faire de la borne minimale", {'intent':'refine','filters':{'max_age':16},'clarify':'filters.min_age'})
                changes[1] = ("retire finalement l'âge minimal et fixe le maximum à 22 ans", {'intent':'refine','filters':{'min_age':None,'max_age':22}})
            elif i == 1:
                changes[0] = ("réduis le budget ; je ne sais pas encore de combien", {'intent':'refine','clarify':'filters.max_budget_eur'})
            elif i == 2:
                changes[1] = ("retire ma préférence pour le pied droit", {'intent':'refine','preferences':{'foot':None}})
            if i == 1:
                changes = [changes[0]]
            elif i == 2:
                changes = [changes[1]]
            elif i > 0:
                changes = [changes[i % 3]]
            for j, (detail, patch) in enumerate(changes):
                turn = dict(user=REFINE[(i*3+j) % len(REFINE)].format(detail=detail), target=patch)
                if patch.get('clarify'):
                    turn['reply'] = "Quel nouvel âge minimal souhaites-tu conserver ?" if patch['clarify'] == 'filters.min_age' else "Quel plafond de valeur marchande souhaites-tu fixer en euros ?"
                turns.append(turn)
        add(turns, f'recommend-bank-{i % len(RECOMMEND):02d}')

    for i in range(32):
        player = rng.choice(people)
        reference = {'name':player['Name'], 'club':player['Team']}
        target = {'intent':'similar','players':[reference]}
        detail = ''
        if i % 3 == 0:
            target['filters'] = {'max_age':24}
            detail = ', en limitant la recherche à 24 ans maximum'
        elif i % 3 == 1:
            position = player['Position']
            position_styles = catalogue.loc[catalogue['Position'].eq(position), 'play style'].dropna()
            styles = sorted({style.strip() for value in position_styles for style in value.split(',') if style.strip()})
            style = rng.choice(styles)
            target['filters'] = {'position':position}
            target['preferences'] = {'play_styles':[style]}
            detail = f', au poste de {POSITIONS[position][3:]}, avec une préférence pour le PlayStyle EA FC {style}'
        else:
            position = player['Position']
            roles = {
                'GK':'gardien relanceur', 'CB':'couverture de la profondeur',
                'LB':'soutien offensif dans le couloir gauche', 'RB':'soutien offensif dans le couloir droit',
                'CDM':'protection devant la défense', 'CM':'relais dans la construction',
                'CAM':'soutien entre les lignes', 'LM':'animation du couloir gauche',
                'RM':'animation du couloir droit', 'LW':'attaque du couloir gauche',
                'RW':'attaque du couloir droit', 'ST':'point de fixation en attaque',
            }
            role = roles[position]
            target['filters'] = {'position':position}
            target['preferences'] = {'tactical_role':role}
            detail = f', au poste de {POSITIONS[position][3:]}, pour un rôle de {role}'
        turns = []
        if i < 6:
            openings = [
                "J'aimerais chercher un profil similaire, mais je dois encore te donner mon joueur de référence.",
                "On va raisonner par ressemblance avec un joueur ; attends que je retrouve son nom.",
                "Je veux une alternative à un joueur précis, dont je n'ai pas encore donné le nom.",
                "Lance une recherche par similarité. Je vais préciser la référence dans un instant.",
                "Mon idée est de partir d'un profil connu pour trouver ses voisins ; le nom arrive.",
                "Je voudrais des joueurs dans le même registre que mon exemple, que je ne t'ai pas encore indiqué.",
            ]
            turns.append(dict(user=openings[i], target={'intent':'similar','clarify':'players'},reply="Quel joueur souhaites-tu utiliser comme référence ?"))
        turns.append(dict(user=SIMILAR[i % len(SIMILAR)].format(name=f"{player['Name']} ({player['Team']})",detail=detail),target=target))
        add(turns, f'similar-bank-{i % len(SIMILAR):02d}')

    for i in range(32):
        pair = rng.sample(people, 2)
        refs = [{'name':p['Name'],'club':p['Team']} for p in pair]
        a,b = [f"{p['Name']} ({p['Team']})" for p in pair]
        turns = []
        if i < 6:
            openings = [
                "Je veux comparer {a} avec un autre joueur ; je te donne le second nom après.",
                "Premier nom pour notre comparatif : {a}. Je cherche encore le deuxième.",
                "Ouvre une comparaison avec {a}, en attendant que je précise son concurrent.",
                "On va confronter deux profils. Pour l'instant, retiens {a} comme premier joueur.",
                "La comparaison part de {a}. Il manque encore le nom de l'autre joueur.",
                "Peux-tu préparer le comparatif de {a} ? Je n'ai pas encore indiqué à qui le comparer.",
            ]
            turns.append(dict(user=openings[i].format(a=a),target={'intent':'compare','players':[refs[0]],'clarify':'players'},reply="Quel deuxième joueur souhaites-tu comparer ?"))
        turns.append(dict(user=COMPARE[i % len(COMPARE)].format(a=a,b=b), target={'intent':'compare','players':refs}))
        add(turns, f'compare-bank-{i % len(COMPARE):02d}')
    for intent, bank in [('tactical_advice',TACTICAL),('out_of_scope',UNRELATED)]:
        for i,text in enumerate(bank):
            add([dict(user=text,target={'intent':intent})], f'{intent}-bank-{i:02d}')

    from src.data.extraction_review_corrections import apply_corrections
    rows = apply_corrections(rows, "validation")
    counts = Counter()
    clarifications = []
    for row in rows:
        active = None
        for index,turn in enumerate(row['turns'],1):
            request = CriteriaRequest.model_validate(turn['target'])
            counts[request.intent] += 1
            if request.intent == 'refine' and row['id'].startswith('val-generated-'):
                previous = active.model_dump(exclude_none=True) if active else {}
                for section in ['filters','preferences']:
                    for field,value in turn['target'].get(section,{}).items():
                        if value is None:
                            assert field in previous.get(section,{}), (row['id'],index,section,field)
            try:
                candidate = update_search(active, request)
                validate_catalogue(candidate if request.intent == 'refine' else request, catalogue)
            except ClarificationNeeded as error:
                assert turn.get('reply'), (row['id'],index,error.field)
                clarifications.append({'id':f"{row['id']}:{index}",'field':error.field})
            except ValidationError:
                raise
            else:
                active = candidate
    assert counts == Counter(recommend=60,similar=40,compare=40,refine=60,tactical_advice=20,out_of_scope=20), counts
    multi_turn_targets = sum(len(row['turns']) for row in rows if 2 <= len(row['turns']) <= 4)
    multi_turn_share = multi_turn_targets / sum(counts.values())
    assert 0.55 <= multi_turn_share <= 0.65, multi_turn_share
    output = ROOT / 'data/training/extraction/full'
    output.mkdir(parents=True,exist_ok=True)
    (output/'validation.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
    report = {
        'input_sha256':input_hashes,
        'seed':SEED,'script':SCRIPT,'counts':dict(counts),'targets':sum(counts.values()),'dialogues':len(rows),
        'existing_targets':sum(initial.values()),'new_targets':sum(counts.values())-sum(initial.values()),
        'multi_turn_targets':multi_turn_targets,'multi_turn_target_share':multi_turn_share,
        'dialogue_lengths':dict(Counter(len(row['turns']) for row in rows)),
        'wording_method':'We combine fresh AI-written French scenario banks with seeded Python catalogue sampling. The banks are embedded in the script. Roots are reused within validation only; wording is not free-form generation per row. We read only the validation seeds and catalogue, never training or test examples. No human review of generated rows is claimed.',
        'wording_roots':sum(map(len,[RECOMMEND,SIMILAR,COMPARE,REFINE,TACTICAL,UNRELATED])) + 12,
        'review_status':'pending','provider':'Codex','model':'unknown',
        'checks':['Pydantic on every target','catalogue labels and references','stateful refinement merge','exact intent quotas','generated null deletions refer to active fields','generated PlayStyles sampled from requested primary position','generated tactical roles follow a position map'],
        'expected_clarifications':clarifications,
        'limitations':['Generated rows require human semantic review.','No cross-partition comparison performed by this isolated generator.','Catalogue sampling does not guarantee a nonempty recommendation result.','Tactical role is context only; no ranking effect is asserted.'],
    }
    (output/'validation_generation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))


if __name__ == '__main__':
    build()
