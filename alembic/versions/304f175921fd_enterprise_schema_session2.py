"""Session 2 (refactoring entreprise) -- schema conforme a
02_Raw_Data_Dictionary.md, valide par le manager.

Cette migration est deliberement SCHEMA-ONLY : aucune logique de
generation, aucune passerelle de validation (Session 4). Les contraintes
implementees ici sont UNIQUEMENT celles qu'une contrainte SQL peut
porter nativement : PK, FK, NOT NULL, CHECK a colonne unique, UNIQUE.

Contraintes DELIBEREMENT NON implementees ici (cross-table / cross-ligne,
ex: somme des tranches = montant facture, quantite retournee <= quantite
vendue, somme des avoirs <= montant facture) -- ce sont des invariants
applicatifs, pas des contraintes de colonne, et appartiennent a la
Passerelle de Validation (Session 4), conformement a l'architecture deja
etablie (voir 02_Raw_Data_Dictionary.md, section 2).

Decision de conception (suit le Dictionnaire valide, PAS le premier
brouillon d'architecture) :
- Produit et Service restent SEPARES (pas unifies en "Offre").
- La geographie est portee par Filiale (pays/region/ville), pas une
  hierarchie a 4 niveaux -- plus simple, deja valide par le manager.
- Commande devient un EN-TETE ; Ligne_Commande porte le detail
  multi-articles -- une evolution reelle par rapport a l'ancien
  fait_commandes (une ligne = un article).

Retro-compatibilite (Session 5 uniquement) : clean.fait_commandes et
clean.fait_ca restent INCHANGES par cette migration -- ils continueront
d'alimenter les Phases 5/6/7/8 existantes sans interruption jusqu'a ce
que la passerelle de recalcul (rollup) soit construite et validee.

Revision ID: 304f175921fd
Revises: None
Create Date: 2026-07-20
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "304f175921fd"
down_revision = "dd2288b72451"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── 1. Entreprise (racine, aucune dependance) ────────────────────────
    op.create_table(
        "entreprise",
        sa.Column("entreprise_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("nom_entreprise", sa.Text, nullable=False),
        sa.Column("secteur_activite", sa.Text, nullable=False),
        sa.Column("modele_affaires", sa.Text, nullable=False),  # B2C | B2B | Hybride
        sa.Column("devise", sa.Text, nullable=False, server_default="EUR"),
        sa.Column("pays_siege", sa.Text, nullable=False),
        sa.Column("date_creation", sa.Date, nullable=False),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_entreprise_modele_affaires", "entreprise",
        "modele_affaires IN ('B2C', 'B2B', 'Hybride')", schema="clean",
    )

    # ── 2. Filiale (depend de Entreprise) ────────────────────────────────
    op.create_table(
        "filiale",
        sa.Column("filiale_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("entreprise_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.entreprise.entreprise_id"), nullable=False),
        sa.Column("nom_filiale", sa.Text, nullable=False),
        sa.Column("type_filiale", sa.Text, nullable=False),  # magasin | entrepot | bureau
        sa.Column("pays", sa.Text, nullable=False),
        sa.Column("region", sa.Text, nullable=False),
        sa.Column("ville", sa.Text, nullable=False),
        sa.Column("adresse", sa.Text, nullable=True),
        sa.Column("date_ouverture", sa.Date, nullable=False),
        sa.Column("active", sa.Boolean, nullable=False, server_default=sa.true()),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_filiale_type", "filiale",
        "type_filiale IN ('magasin', 'entrepot', 'bureau')", schema="clean",
    )

    # ── 3. Service (nouveau, parallele a dim_produit -- SCD2 pour la      ─
    #      meme raison que Produit : l'historique de prix affecte la      ─
    #      marge, voir le document d'architecture) ───────────────────────
    op.create_table(
        "service",
        sa.Column("sk", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("service_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("nom_service", sa.Text, nullable=False),
        sa.Column("categorie", sa.Text, nullable=False),
        sa.Column("prix_engagement", sa.Numeric, nullable=False),
        sa.Column("cout_unitaire", sa.Numeric, nullable=False),
        sa.Column("recurrent", sa.Boolean, nullable=False),
        sa.Column("duree_recurrence_jours", sa.Integer, nullable=True),
        sa.Column("date_lancement", sa.Date, nullable=False),
        sa.Column("actif", sa.Boolean, nullable=False, server_default=sa.true()),
        sa.Column("valide_depuis", sa.Date, nullable=False),
        sa.Column("valide_jusqu_a", sa.Date, nullable=True),
        sa.Column("est_courant", sa.Boolean, nullable=False, server_default=sa.true()),
        schema="clean",
    )
    op.create_index("ix_clean_service_courant", "service", ["service_id", "est_courant"], schema="clean")
    op.create_check_constraint(
        "ck_service_marge_positive", "service", "cout_unitaire < prix_engagement", schema="clean",
    )
    op.create_check_constraint(
        "ck_service_recurrence_coherente", "service",
        "(recurrent = false AND duree_recurrence_jours IS NULL) OR "
        "(recurrent = true AND duree_recurrence_jours IS NOT NULL)",
        schema="clean",
    )

    # ── 4. Extension de dim_produit (poids_kg) et de dim_client ──────────
    op.add_column("dim_produit", sa.Column("poids_kg", sa.Numeric, nullable=True), schema="clean")
    op.create_check_constraint(
        "ck_produit_marge_positive", "dim_produit", "cout_unitaire < prix_unitaire", schema="clean",
    )

    op.add_column("dim_client", sa.Column("filiale_id", postgresql.UUID(as_uuid=True),
                                            sa.ForeignKey("clean.filiale.filiale_id"), nullable=True), schema="clean")
    op.add_column("dim_client", sa.Column("type_client", sa.Text, nullable=True), schema="clean")
    op.add_column("dim_client", sa.Column("pays", sa.Text, nullable=True), schema="clean")
    op.add_column("dim_client", sa.Column("ville", sa.Text, nullable=True), schema="clean")
    op.create_check_constraint(
        "ck_client_type", "dim_client", "type_client IN ('B2C', 'B2B')", schema="clean",
    )
    # NOTE: type_client/pays/ville sont nullable ici pour permettre une
    # migration en douceur des lignes deja existantes (retro-compatibilite,
    # Session 5) -- le generateur (Session 3) les renseignera toujours pour
    # les NOUVEAUX clients ; on ne force pas NOT NULL avant que les donnees
    # existantes soient elles-memes migrees.

    # ── 5. Commande (nouvel en-tete -- distinct de clean.fait_commandes,  ─
    #      qui reste inchange pour la retro-compatibilite) ────────────────
    op.create_table(
        "commande",
        sa.Column("commande_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("client_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.dim_client.client_id"), nullable=False),
        sa.Column("filiale_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.filiale.filiale_id"), nullable=True),
        sa.Column("canal_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.dim_canal.canal_id"), nullable=False),
        sa.Column("date_commande", sa.Date, nullable=False),
        sa.Column("montant_total_contractuel", sa.Numeric, nullable=False),
        sa.Column("statut", sa.Text, nullable=False),  # validee | annulee
        schema="clean",
    )
    op.create_check_constraint(
        "ck_commande_statut", "commande", "statut IN ('validee', 'annulee')", schema="clean",
    )
    op.create_check_constraint(
        "ck_commande_montant_positif", "commande", "montant_total_contractuel >= 0", schema="clean",
    )

    # ── 6. Ligne de Commande (nouveau -- une Commande a >=1 ligne,        ─
    #      applique au niveau applicatif, pas SQL : Postgres ne peut pas   ─
    #      exiger "au moins une ligne enfant" via une contrainte de table) ─
    op.create_table(
        "ligne_commande",
        sa.Column("ligne_commande_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("commande_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.commande.commande_id"), nullable=False),
        sa.Column("offre_id", postgresql.UUID(as_uuid=True), nullable=False),  # produit_id OU service_id -- voir note
        sa.Column("type_offre", sa.Text, nullable=False),  # produit | service
        sa.Column("quantite", sa.Integer, nullable=False),
        sa.Column("prix_unitaire_facture", sa.Numeric, nullable=False),
        sa.Column("montant_ligne", sa.Numeric, nullable=False),
        schema="clean",
    )
    op.create_index("ix_clean_ligne_commande_commande", "ligne_commande", ["commande_id"], schema="clean")
    op.create_check_constraint(
        "ck_ligne_type_offre", "ligne_commande", "type_offre IN ('produit', 'service')", schema="clean",
    )
    op.create_check_constraint(
        "ck_ligne_quantite_positive", "ligne_commande", "quantite > 0", schema="clean",
    )
    # NOTE IMPORTANTE: offre_id n'a PAS de contrainte FK unique vers une
    # seule table -- il reference soit dim_produit.produit_id (via
    # type_offre='produit'), soit clean.service.service_id (via
    # type_offre='service'). Postgres ne supporte pas nativement une FK
    # polymorphe conditionnelle ; ceci est verifie au niveau applicatif
    # (passerelle de validation, Session 4), pas ici -- un choix
    # deliberement documente, pas un oubli.

    # ── 7. Facture (1:1 avec Commande) ────────────────────────────────────
    op.create_table(
        "facture",
        sa.Column("facture_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("commande_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.commande.commande_id"), nullable=False, unique=True),
        sa.Column("date_facture", sa.Date, nullable=False),
        sa.Column("montant_ht", sa.Numeric, nullable=False),
        sa.Column("taux_tva", sa.Numeric, nullable=False),
        sa.Column("montant_ttc", sa.Numeric, nullable=False),
        sa.Column("statut", sa.Text, nullable=False),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_facture_statut", "facture",
        "statut IN ('emise', 'payee', 'partiellement_payee', 'en_retard', 'annulee')", schema="clean",
    )
    op.create_check_constraint(
        "ck_facture_montants_positifs", "facture",
        "montant_ht >= 0 AND montant_ttc >= 0 AND taux_tva >= 0", schema="clean",
    )

    # ── 8. Paiement (1:N avec Facture) ────────────────────────────────────
    op.create_table(
        "paiement",
        sa.Column("paiement_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("facture_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.facture.facture_id"), nullable=False),
        sa.Column("mode_paiement", sa.Text, nullable=False),  # direct | differe | tranches
        sa.Column("numero_tranche", sa.Integer, nullable=False),
        sa.Column("montant_echeance", sa.Numeric, nullable=False),
        sa.Column("date_echeance", sa.Date, nullable=False),
        sa.Column("date_paiement_reel", sa.Date, nullable=True),
        sa.Column("statut", sa.Text, nullable=False),  # planifie | paye | en_retard | defaut
        schema="clean",
    )
    op.create_index("ix_clean_paiement_facture", "paiement", ["facture_id"], schema="clean")
    op.create_check_constraint(
        "ck_paiement_mode", "paiement", "mode_paiement IN ('direct', 'differe', 'tranches')", schema="clean",
    )
    op.create_check_constraint(
        "ck_paiement_statut", "paiement",
        "statut IN ('planifie', 'paye', 'en_retard', 'defaut')", schema="clean",
    )
    op.create_check_constraint(
        "ck_paiement_montant_positif", "paiement", "montant_echeance > 0", schema="clean",
    )
    op.create_check_constraint(
        "ck_paiement_statut_date_coherent", "paiement",
        "(statut = 'paye' AND date_paiement_reel IS NOT NULL) OR "
        "(statut != 'paye' AND date_paiement_reel IS NULL)",
        schema="clean",
    )

    # ── 9. Incident de Livraison ──────────────────────────────────────────
    op.create_table(
        "incident_livraison",
        sa.Column("incident_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("commande_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.commande.commande_id"), nullable=False),
        sa.Column("date_incident", sa.Date, nullable=False),
        sa.Column("type_incident", sa.Text, nullable=False),
        sa.Column("delai_impact_jours", sa.Integer, nullable=True),
        sa.Column("resolu", sa.Boolean, nullable=False, server_default=sa.false()),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_incident_type", "incident_livraison",
        "type_incident IN ('retard', 'perte', 'dommage', 'adresse_incorrecte')", schema="clean",
    )

    # ── 10. Service Apres-Vente ────────────────────────────────────────────
    op.create_table(
        "sav",
        sa.Column("sav_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("commande_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.commande.commande_id"), nullable=True),
        sa.Column("client_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.dim_client.client_id"), nullable=False),
        sa.Column("date_ouverture", sa.Date, nullable=False),
        sa.Column("date_resolution", sa.Date, nullable=True),
        sa.Column("type_intervention", sa.Text, nullable=False),
        sa.Column("cout_interne", sa.Numeric, nullable=False),
        sa.Column("statut", sa.Text, nullable=False),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_sav_statut", "sav", "statut IN ('ouvert', 'resolu', 'escalade')", schema="clean",
    )
    op.create_check_constraint(
        "ck_sav_cout_positif", "sav", "cout_interne >= 0", schema="clean",
    )
    op.create_check_constraint(
        "ck_sav_resolution_coherente", "sav",
        "(statut = 'resolu' AND date_resolution IS NOT NULL) OR (statut != 'resolu')",
        schema="clean",
    )

    # ── 11. Retour ─────────────────────────────────────────────────────────
    op.create_table(
        "retour",
        sa.Column("retour_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("commande_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.commande.commande_id"), nullable=False),
        sa.Column("offre_id", postgresql.UUID(as_uuid=True), nullable=False),  # reference dim_produit.produit_id
        sa.Column("quantite", sa.Integer, nullable=False),
        sa.Column("date_retour", sa.Date, nullable=False),
        sa.Column("motif", sa.Text, nullable=False),
        sa.Column("avoir_id", postgresql.UUID(as_uuid=True), nullable=True),  # FK ajoutee apres creation de Avoir
        schema="clean",
    )
    op.create_check_constraint(
        "ck_retour_motif", "retour",
        "motif IN ('defaut', 'erreur_commande', 'insatisfaction', 'autre')", schema="clean",
    )
    op.create_check_constraint(
        "ck_retour_quantite_positive", "retour", "quantite > 0", schema="clean",
    )

    # ── 12. Avoir ──────────────────────────────────────────────────────────
    op.create_table(
        "avoir",
        sa.Column("avoir_id", postgresql.UUID(as_uuid=True), primary_key=True,
                   server_default=sa.text("gen_random_uuid()")),
        sa.Column("facture_id", postgresql.UUID(as_uuid=True),
                   sa.ForeignKey("clean.facture.facture_id"), nullable=False),
        sa.Column("date_avoir", sa.Date, nullable=False),
        sa.Column("montant", sa.Numeric, nullable=False),
        sa.Column("motif", sa.Text, nullable=False),
        schema="clean",
    )
    op.create_check_constraint(
        "ck_avoir_motif", "avoir",
        "motif IN ('retour', 'geste_commercial', 'erreur_facturation', 'autre')", schema="clean",
    )
    op.create_check_constraint(
        "ck_avoir_montant_positif", "avoir", "montant > 0", schema="clean",
    )
    # NOTE: "montant <= facture.montant_ttc" (individuellement) et "somme
    # des avoirs <= facture.montant_ttc" (cumulativement) sont des
    # contraintes CROSS-TABLE -- non exprimables en CHECK simple. Verifiees
    # par la Passerelle de Validation (Session 4), pas ici. Documente dans
    # le Dictionnaire de Donnees Brutes, section 2.13.

    # Ajout de la FK retour.avoir_id -> avoir.avoir_id maintenant que la
    # table Avoir existe (ordre de creation oblige : Retour est cree avant
    # Avoir car Avoir.facture_id existe deja, mais Retour.avoir_id ne peut
    # etre contraint qu'apres coup)
    op.create_foreign_key(
        "fk_retour_avoir", "retour", "avoir", ["avoir_id"], ["avoir_id"],
        source_schema="clean", referent_schema="clean",
    )


def downgrade() -> None:
    op.drop_constraint("fk_retour_avoir", "retour", schema="clean", type_="foreignkey")
    op.drop_table("avoir", schema="clean")
    op.drop_table("retour", schema="clean")
    op.drop_table("sav", schema="clean")
    op.drop_table("incident_livraison", schema="clean")
    op.drop_table("paiement", schema="clean")
    op.drop_table("facture", schema="clean")
    op.drop_table("ligne_commande", schema="clean")
    op.drop_table("commande", schema="clean")

    op.drop_constraint("ck_client_type", "dim_client", schema="clean", type_="check")
    op.drop_column("dim_client", "ville", schema="clean")
    op.drop_column("dim_client", "pays", schema="clean")
    op.drop_column("dim_client", "type_client", schema="clean")
    op.drop_column("dim_client", "filiale_id", schema="clean")

    op.drop_constraint("ck_produit_marge_positive", "dim_produit", schema="clean", type_="check")
    op.drop_column("dim_produit", "poids_kg", schema="clean")

    op.drop_table("service", schema="clean")
    op.drop_table("filiale", schema="clean")
    op.drop_table("entreprise", schema="clean")
