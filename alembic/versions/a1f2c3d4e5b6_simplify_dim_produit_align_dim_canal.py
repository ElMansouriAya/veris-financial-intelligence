"""Session Persistance (schema Entreprise) -- simplifie clean.dim_produit
et aligne clean.dim_canal sur ce que enterprise_generator/ produit
reellement.

CONTEXTE -- verification pre-persistance (chantier "Point 2 : persistance
en base"), avant d'ecrire le moindre INSERT : comparaison colonne par
colonne entre les DataFrames reels de enterprise_generator/ et le schema
clean.* deja migre en Session 2. 12 des 14 tables correspondaient deja
exactement. Deux ecarts trouves :

1. clean.dim_produit etait concu en SCD Type 2 (sk, valide_depuis,
   valide_jusqu_a, est_courant, actif, date_lancement, sous_categorie) --
   une decision DELIBEREE et documentee de la migration d04e28a70a7e
   ("un changement de prix produit affecte le calcul de marge historique").
   Verifie que cette protection ne s'applique pas au nouveau generateur :
   (a) enterprise_generator/entities_dim.py::generate_produits tire les
   prix UNE SEULE FOIS par simulation, jamais de variation dans le temps ;
   (b) meme si le prix catalogue changeait, clean.ligne_commande capture
   deja prix_unitaire_facture au niveau de la transaction -- c'est CETTE
   colonne, pas dim_produit, qui protege les calculs de marge historique.
   Le SCD2 proregerait donc une variation qui n'existe pas, via un
   mecanisme qui n'est de toute facon pas celui qui protege reellement
   la marge ici. Simplifie en dimension SCD Type 1 (une ligne par
   produit), coherent avec dim_canal/dim_client/dim_campagne.

2. clean.dim_canal avait deja `type`/`plateforme` en base, mais
   enterprise_generator/entities_dim.py::generate_canaux ne les
   produisait pas (et son propre nommage de canal divergeait legerement
   des archetypes deja utilises ailleurs dans le meme generateur, cf.
   enterprise_generator/marketing.py). Corrige cote generateur (pas cote
   schema) -- colonnes renommees ici pour la convention
   prefixee-par-entite deja actee (nom_produit) : nom -> nom_canal,
   type -> type_canal.

PORTEE : uniquement clean.* -- raw.dim_produit/raw.dim_canal restent
inchangees, toujours liees au pipeline ETL Phase 3 (synthetic/), pas
encore etendu au generateur entreprise.

Revision ID: a1f2c3d4e5b6
Revises: 304f175921fd
Create Date: 2026-08-19
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "a1f2c3d4e5b6"
down_revision = "304f175921fd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── clean.dim_produit : SCD2 -> SCD1 (une ligne par produit) ────────
    op.drop_index("ix_clean_dim_produit_courant", table_name="dim_produit", schema="clean")
    op.drop_column("dim_produit", "sk", schema="clean")
    op.drop_column("dim_produit", "sous_categorie", schema="clean")
    op.drop_column("dim_produit", "date_lancement", schema="clean")
    op.drop_column("dim_produit", "actif", schema="clean")
    op.drop_column("dim_produit", "valide_depuis", schema="clean")
    op.drop_column("dim_produit", "valide_jusqu_a", schema="clean")
    op.drop_column("dim_produit", "est_courant", schema="clean")
    op.alter_column("dim_produit", "nom", new_column_name="nom_produit", schema="clean")
    op.create_primary_key("pk_clean_dim_produit", "dim_produit", ["produit_id"], schema="clean")

    # ── clean.dim_canal : alignement de nommage avec le generateur ──────
    op.alter_column("dim_canal", "nom", new_column_name="nom_canal", schema="clean")
    op.alter_column("dim_canal", "type", new_column_name="type_canal", schema="clean")


def downgrade() -> None:
    op.alter_column("dim_canal", "type_canal", new_column_name="type", schema="clean")
    op.alter_column("dim_canal", "nom_canal", new_column_name="nom", schema="clean")

    op.drop_constraint("pk_clean_dim_produit", "dim_produit", schema="clean", type_="primary")
    op.alter_column("dim_produit", "nom_produit", new_column_name="nom", schema="clean")
    op.add_column("dim_produit", sa.Column("sk", sa.Integer, autoincrement=True), schema="clean")
    op.add_column("dim_produit", sa.Column("est_courant", sa.Boolean, nullable=False, server_default=sa.true()), schema="clean")
    op.add_column("dim_produit", sa.Column("valide_jusqu_a", sa.Date, nullable=True), schema="clean")
    op.add_column("dim_produit", sa.Column("valide_depuis", sa.Date, nullable=False, server_default=sa.func.current_date()), schema="clean")
    op.add_column("dim_produit", sa.Column("actif", sa.Boolean, nullable=False, server_default=sa.true()), schema="clean")
    op.add_column("dim_produit", sa.Column("date_lancement", sa.Date, nullable=True), schema="clean")
    op.add_column("dim_produit", sa.Column("sous_categorie", sa.Text), schema="clean")
    op.create_index("ix_clean_dim_produit_courant", "dim_produit", ["produit_id", "est_courant"], schema="clean")
