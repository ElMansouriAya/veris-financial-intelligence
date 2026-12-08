"""Session Persistance (schema Entreprise) -- corrige
ck_paiement_statut_date_coherent : la contrainte d'origine exigeait
date_paiement_reel IS NULL pour tout statut != 'paye', mais 'en_retard'
represente un paiement HONORE (finalement recu), juste en retard --
avec une vraie date_paiement_reel, deliberement.

CONTEXTE -- trouve en testant la persistance reelle du dataset genere
(enterprise_generator/transactions.py::generate_paiements calcule
explicitement date_paiement_reel pour statut='en_retard', 6 a 25 jours
apres l'echeance). Verifie AVANT de changer quoi que ce soit que ce
n'est pas une erreur du generateur : enterprise_features/payments.py
s'appuie dessus de facon deliberee et deja fonctionnelle --
taux_retard_paiement_30j (C.3) calcule la part des paiements HONORES
(paye + en_retard) qui l'ont ete en retard ; delai_moyen_paiement_facture
(C.4) calcule le delai moyen a partir de date_paiement_reel sans exclure
en_retard. Retirer cette date aurait biaise C.4 en excluant precisement
les paiements les plus tardifs. La contrainte d'origine etait donc trop
stricte par rapport a une semantique deja utilisee et validee ailleurs
dans le projet -- corrigee ici, pas le generateur ni les features.

Nouvelle regle : date_paiement_reel IS NOT NULL <=> statut IN
('paye', 'en_retard') -- 'defaut' et 'planifie' n'ont jamais de date
reelle (jamais recus / pas encore echus).

Revision ID: b2e3d4f5a6c7
Revises: a1f2c3d4e5b6
Create Date: 2026-08-19
"""
from alembic import op

revision = "b2e3d4f5a6c7"
down_revision = "a1f2c3d4e5b6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("ck_paiement_statut_date_coherent", "paiement", schema="clean", type_="check")
    op.create_check_constraint(
        "ck_paiement_statut_date_coherent", "paiement",
        "(statut IN ('paye', 'en_retard') AND date_paiement_reel IS NOT NULL) "
        "OR (statut IN ('defaut', 'planifie') AND date_paiement_reel IS NULL)",
        schema="clean",
    )


def downgrade() -> None:
    op.drop_constraint("ck_paiement_statut_date_coherent", "paiement", schema="clean", type_="check")
    op.create_check_constraint(
        "ck_paiement_statut_date_coherent", "paiement",
        "(statut = 'paye' AND date_paiement_reel IS NOT NULL) "
        "OR (statut != 'paye' AND date_paiement_reel IS NULL)",
        schema="clean",
    )
