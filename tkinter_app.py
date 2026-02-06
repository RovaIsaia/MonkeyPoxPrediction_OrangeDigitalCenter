import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import joblib
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from datetime import datetime
import os

class ModernMonkeyPoxPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MonkeyPox Diagnostic Assistant Pro")
        self.root.geometry("700x800")
        self.root.configure(bg='#f8f9fa')
        
        # Configuration des couleurs et polices
        self.COLORS = {
            'primary': '#3498db',
            'secondary': '#2ecc71',
            'danger': '#e74c3c',
            'warning': '#f39c12',
            'dark': '#2c3e50',
            'light': '#ecf0f1',
            'success': '#27ae60',
            'info': '#3498db'
        }
        
        self.FONTS = {
            'title': ('Segoe UI', 18, 'bold'),
            'heading': ('Segoe UI', 12, 'bold'),
            'normal': ('Segoe UI', 10),
            'button': ('Segoe UI', 10, 'bold')
        }
        
        # Variables pour les informations patient
        self.patient_vars = {
            'nom': tk.StringVar(value=""),
            'age': tk.StringVar(value=""),
            'genre': tk.StringVar(value="Masculin")
        }
        
        # Variables pour les symptômes
        self.symptom_vars = {
            'Systemic Illness': tk.IntVar(value=0),
            'Rectal Pain': tk.IntVar(value=0),
            'Sore Throat': tk.IntVar(value=0),
            'Penile Oedema': tk.IntVar(value=0),
            'Oral Lesions': tk.IntVar(value=0),
            'Solitary Lesion': tk.IntVar(value=0),
            'Swollen Tonsils': tk.IntVar(value=0),
            'HIV Infection': tk.IntVar(value=0),
            'Sexually Transmitted Infection': tk.IntVar(value=0)
        }
        
        # Dictionnaire pour les indicateurs de symptômes
        self.symptom_indicators = {}
        
        # Variables pour le résultat
        self.result_var = tk.StringVar(value="👨‍⚕️ En attente d'analyse...")
        self.probability_var = tk.StringVar(value="")
        self.risk_level_var = tk.StringVar(value="")
        
        # Charger le modèle et scaler
        self.load_models()
        
        # Construire l'interface
        self.setup_ui()
        
    def load_models(self):
        """Charge le modèle XGBoost et le scaler"""
        try:
            self.model = joblib.load('model/monkeypox_xgboost_model_20260205_101647.pkl')
            self.scaler = joblib.load('model/monkeypox_scaler.pkl')
            print("✅ Modèle et scaler chargés avec succès")
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de charger les modèles:\n{str(e)}")
            self.root.destroy()
    
    def setup_ui(self):
        """Configure l'interface utilisateur"""
        # Cadre principal avec scrollbar
        main_container = tk.Frame(self.root, bg=self.COLORS['light'])
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Canvas pour le scrolling
        canvas = tk.Canvas(main_container, bg=self.COLORS['light'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(main_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.COLORS['light'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Header avec logo
        header_frame = tk.Frame(scrollable_frame, bg=self.COLORS['primary'], height=120)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        header_frame.pack_propagate(False)
        
        header_content = tk.Frame(header_frame, bg=self.COLORS['primary'])
        header_content.pack(expand=True)
        
        tk.Label(
            header_content,
            text="🦠",
            font=('Arial', 40),
            bg=self.COLORS['primary'],
            fg='white'
        ).pack(side=tk.LEFT, padx=(20, 10))
        
        title_frame = tk.Frame(header_content, bg=self.COLORS['primary'])
        title_frame.pack(side=tk.LEFT)
        
        tk.Label(
            title_frame,
            text="MonkeyPox Diagnostic Assistant",
            font=self.FONTS['title'],
            bg=self.COLORS['primary'],
            fg='white'
        ).pack(anchor='w')
        
        tk.Label(
            title_frame,
            text="Système intelligent d'aide au diagnostic médical",
            font=('Segoe UI', 10),
            bg=self.COLORS['primary'],
            fg='#ecf0f1'
        ).pack(anchor='w')
        
        # Contenu principal
        content_frame = tk.Frame(scrollable_frame, bg=self.COLORS['light'], padx=30)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Section 1: Informations Patient
        self.create_patient_section(content_frame)
        
        # Section 2: Symptômes
        self.create_symptoms_section(content_frame)
        
        # Section 3: Boutons d'action
        self.create_action_buttons(content_frame)
        
        # Section 4: Résultats
        self.create_results_section(content_frame)
        
        # Footer
        footer_frame = tk.Frame(scrollable_frame, bg=self.COLORS['dark'], height=60)
        footer_frame.pack(fill=tk.X, pady=(20, 0))
        footer_frame.pack_propagate(False)
        
        tk.Label(
            footer_frame,
            text="© 2024 MonkeyPox Diagnostic Assistant - Pour usage médical professionnel",
            font=('Segoe UI', 9),
            bg=self.COLORS['dark'],
            fg='#bdc3c7'
        ).pack(expand=True)
        
        # Pack canvas et scrollbar
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
    def create_patient_section(self, parent):
        """Crée la section informations patient"""
        patient_frame = tk.LabelFrame(
            parent,
            text="👤 Informations Patient",
            font=self.FONTS['heading'],
            bg='white',
            fg=self.COLORS['dark'],
            relief=tk.GROOVE,
            borderwidth=2,
            padx=20,
            pady=15
        )
        patient_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Grille pour les champs
        fields = [
            ("Nom complet:", self.patient_vars['nom'], 0),
            ("Âge:", self.patient_vars['age'], 1),
            ("Genre:", self.patient_vars['genre'], 2)
        ]
        
        for i, (label, var, row) in enumerate(fields):
            tk.Label(
                patient_frame,
                text=label,
                font=self.FONTS['normal'],
                bg='white',
                fg=self.COLORS['dark']
            ).grid(row=row, column=0, sticky='w', pady=8, padx=(0, 10))
            
            if label == "Genre:":
                # Menu déroulant pour le genre
                genre_menu = ttk.Combobox(
                    patient_frame,
                    textvariable=var,
                    values=["Masculin", "Féminin", "Autre"],
                    state="readonly",
                    font=self.FONTS['normal'],
                    width=20
                )
                genre_menu.grid(row=row, column=1, sticky='w', pady=8)
            else:
                # Champ de saisie
                entry = tk.Entry(
                    patient_frame,
                    textvariable=var,
                    font=self.FONTS['normal'],
                    bg='white',
                    relief=tk.SOLID,
                    borderwidth=1,
                    width=30
                )
                entry.grid(row=row, column=1, sticky='w', pady=8)
    
    def create_symptoms_section(self, parent):
        """Crée la section des symptômes"""
        symptoms_frame = tk.LabelFrame(
            parent,
            text="🤒 Symptômes Cliniques",
            font=self.FONTS['heading'],
            bg='white',
            fg=self.COLORS['dark'],
            relief=tk.GROOVE,
            borderwidth=2,
            padx=20,
            pady=15
        )
        symptoms_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Description des symptômes
        desc_frame = tk.Frame(symptoms_frame, bg='white')
        desc_frame.pack(fill=tk.X, pady=(0, 15))
        
        tk.Label(
            desc_frame,
            text="Cochez les symptômes présents (1 = Oui, 0 = Non)",
            font=('Segoe UI', 9, 'italic'),
            bg='white',
            fg='#7f8c8d'
        ).pack(anchor='w')
        
        # Cadre pour les checkboxes avec grille
        check_frame = tk.Frame(symptoms_frame, bg='white')
        check_frame.pack(fill=tk.BOTH, expand=True)
        
        symptoms_list = list(self.symptom_vars.keys())
        
        # Organiser en 3 colonnes
        num_columns = 3
        for i, symptom in enumerate(symptoms_list):
            row = i // num_columns
            col = i % num_columns
            
            # Frame pour chaque symptôme
            symptom_item = tk.Frame(check_frame, bg='white')
            symptom_item.grid(row=row, column=col, sticky='w', padx=10, pady=8)
            
            # Checkbox stylisée
            cb = tk.Checkbutton(
                symptom_item,
                text=symptom,
                variable=self.symptom_vars[symptom],
                onvalue=1,
                offvalue=0,
                font=self.FONTS['normal'],
                bg='white',
                activebackground='white',
                selectcolor='white',
                command=lambda s=symptom: self.update_symptom_display(s)
            )
            cb.pack(anchor='w')
            
            # Indicateur visuel
            indicator = tk.Label(
                symptom_item,
                text="● Non",
                font=('Segoe UI', 8),
                bg='white',
                fg='#95a5a6'
            )
            indicator.pack(anchor='w', padx=(20, 0))
            self.symptom_indicators[symptom] = indicator
    
    def create_action_buttons(self, parent):
        """Crée les boutons d'action"""
        button_frame = tk.Frame(parent, bg=self.COLORS['light'])
        button_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Bouton Prédire
        predict_btn = tk.Button(
            button_frame,
            text="🔍 ANALYSER LE PATIENT",
            command=self.predict,
            font=self.FONTS['button'],
            bg=self.COLORS['primary'],
            fg='white',
            activebackground=self.COLORS['info'],
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=12,
            cursor='hand2'
        )
        predict_btn.pack(side=tk.LEFT, padx=(0, 10))
        
        # Bouton Exporter PDF
        export_btn = tk.Button(
            button_frame,
            text="📄 GÉNÉRER RAPPORT",
            command=self.export_to_pdf,
            font=self.FONTS['button'],
            bg=self.COLORS['secondary'],
            fg='white',
            activebackground='#27ae60',
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=12,
            cursor='hand2'
        )
        export_btn.pack(side=tk.LEFT, padx=10)
        
        # Bouton Réinitialiser
        reset_btn = tk.Button(
            button_frame,
            text="🔄 TOUT EFFACER",
            command=self.reset_form,
            font=self.FONTS['button'],
            bg=self.COLORS['warning'],
            fg='white',
            activebackground='#e67e22',
            activeforeground='white',
            relief=tk.FLAT,
            padx=30,
            pady=12,
            cursor='hand2'
        )
        reset_btn.pack(side=tk.LEFT, padx=(10, 0))
    
    def create_results_section(self, parent):
        """Crée la section des résultats"""
        results_frame = tk.LabelFrame(
            parent,
            text="📊 Résultats d'Analyse",
            font=self.FONTS['heading'],
            bg='white',
            fg=self.COLORS['dark'],
            relief=tk.GROOVE,
            borderwidth=2,
            padx=20,
            pady=20
        )
        results_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Cadre pour les résultats
        result_display = tk.Frame(results_frame, bg='white')
        result_display.pack(fill=tk.BOTH, expand=True)
        
        # Diagnostic principal
        self.result_label = tk.Label(
            result_display,
            textvariable=self.result_var,
            font=('Segoe UI', 14, 'bold'),
            bg='white',
            fg=self.COLORS['dark'],
            wraplength=600,
            justify='left'
        )
        self.result_label.pack(anchor='w', pady=(0, 10))
        
        # Probabilité
        prob_frame = tk.Frame(result_display, bg='white')
        prob_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(
            prob_frame,
            text="Probabilité: ",
            font=('Segoe UI', 11, 'bold'),
            bg='white',
            fg=self.COLORS['dark']
        ).pack(side=tk.LEFT)
        
        self.prob_label = tk.Label(
            prob_frame,
            textvariable=self.probability_var,
            font=('Segoe UI', 11),
            bg='white',
            fg=self.COLORS['info']
        )
        self.prob_label.pack(side=tk.LEFT, padx=(5, 0))
        
        # Niveau de risque
        risk_frame = tk.Frame(result_display, bg='white')
        risk_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(
            risk_frame,
            text="Niveau de risque: ",
            font=('Segoe UI', 11, 'bold'),
            bg='white',
            fg=self.COLORS['dark']
        ).pack(side=tk.LEFT)
        
        self.risk_label = tk.Label(
            risk_frame,
            textvariable=self.risk_level_var,
            font=('Segoe UI', 11),
            bg='white',
            fg=self.COLORS['warning']
        )
        self.risk_label.pack(side=tk.LEFT, padx=(5, 0))
    
    def update_symptom_display(self, symptom):
        """Met à jour l'affichage du symptôme"""
        value = self.symptom_vars[symptom].get()
        indicator = self.symptom_indicators.get(symptom)
        
        if indicator:
            if value == 1:
                indicator.config(text="● Oui", fg=self.COLORS['success'])
            else:
                indicator.config(text="● Non", fg='#95a5a6')
    
    def predict(self):
        """Effectue la prédiction avec le modèle"""
        try:
            # Vérifier les informations patient
            if not self.patient_vars['nom'].get().strip():
                messagebox.showwarning("Information manquante", "Veuillez renseigner le nom du patient.")
                return
            
            # Récupérer les valeurs des symptômes
            data = {name: var.get() for name, var in self.symptom_vars.items()}
            
            # Vérifier si au moins un symptôme est renseigné
            if all(value == 0 for value in data.values()):
                messagebox.showwarning("Avertissement", "Veuillez renseigner au moins un symptôme.")
                return
            
            # Convertir en DataFrame
            df = pd.DataFrame([data])
            
            # Normaliser les données
            X_scaled = self.scaler.transform(df)
            
            # Prédiction
            prediction = self.model.predict(X_scaled)[0]
            probability = self.model.predict_proba(X_scaled)[0]
            
            # Mettre à jour l'affichage
            if prediction == 1:
                prob_positive = probability[1] * 100
                self.result_var.set(f"⚠️ PRÉDICTION POSITIVE - MonkeyPox suspecté")
                self.result_label.config(fg=self.COLORS['danger'])
                
                self.probability_var.set(f"{prob_positive:.1f}%")
                self.prob_label.config(fg=self.COLORS['danger'])
                
                # Déterminer le niveau de risque
                if prob_positive > 70:
                    risk = "ÉLEVÉ"
                    risk_color = self.COLORS['danger']
                    advice = "Consultation urgente requise"
                elif prob_positive > 40:
                    risk = "MODÉRÉ"
                    risk_color = self.COLORS['warning']
                    advice = "Consultation médicale nécessaire"
                else:
                    risk = "FAIBLE"
                    risk_color = self.COLORS['success']
                    advice = "Surveillance recommandée"
                
                self.risk_level_var.set(f"{risk} - {advice}")
                self.risk_label.config(fg=risk_color)
                
            else:
                prob_negative = probability[0] * 100
                self.result_var.set(f"✅ PRÉDICTION NÉGATIVE - MonkeyPox non suspecté")
                self.result_label.config(fg=self.COLORS['success'])
                
                self.probability_var.set(f"{prob_negative:.1f}%")
                self.prob_label.config(fg=self.COLORS['success'])
                
                if prob_negative > 80:
                    self.risk_level_var.set("FAIBLE - Risque minimal")
                    self.risk_label.config(fg=self.COLORS['success'])
                else:
                    self.risk_level_var.set("MODÉRÉ - Surveillance recommandée")
                    self.risk_label.config(fg=self.COLORS['warning'])
            
            # Mettre à jour tous les indicateurs de symptômes
            for symptom in self.symptom_vars:
                self.update_symptom_display(symptom)
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la prédiction:\n{str(e)}")
    
    def export_to_pdf(self):
        """Exporte les résultats en PDF"""
        try:
            # Vérifier si une analyse a été faite
            if "En attente" in self.result_var.get():
                if not messagebox.askyesno("Analyse requise", 
                                          "Aucune analyse n'a été effectuée.\nVoulez-vous analyser d'abord ?"):
                    return
                self.predict()
            
            # Demander où sauvegarder le fichier
            patient_name = self.patient_vars['nom'].get().strip() or "Patient"
            default_filename = f"Rapport_MonkeyPox_{patient_name}_{datetime.now().strftime('%Y%m%d')}.pdf"
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                initialfile=default_filename
            )
            
            if not filename:
                return
            
            # Générer le PDF
            self.create_pdf(filename)
            
            messagebox.showinfo("Succès", 
                              f"📄 Rapport PDF généré avec succès !\n\n"
                              f"Fichier: {os.path.basename(filename)}\n"
                              f"Emplacement: {os.path.dirname(filename)}")
            
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de la génération du PDF:\n{str(e)}")
    
    def create_pdf(self, filename):
        """Crée le document PDF avec design professionnel"""
        # Récupérer les données
        patient_data = {
            'Nom': self.patient_vars['nom'].get() or "Non renseigné",
            'Âge': self.patient_vars['age'].get() or "Non renseigné",
            'Genre': self.patient_vars['genre'].get()
        }
        
        symptoms_data = {name: "OUI" if var.get() == 1 else "NON" 
                        for name, var in self.symptom_vars.items()}
        
        result_text = self.result_var.get()
        prob_text = self.probability_var.get()
        risk_text = self.risk_level_var.get()
        
        # Créer le document
        doc = SimpleDocTemplate(filename, pagesize=A4)
        story = []
        styles = getSampleStyleSheet()
        
        # Styles personnalisés
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=20,
            textColor=colors.HexColor(self.COLORS['primary']),
            alignment=1,
            spaceAfter=20
        )
        
        section_style = ParagraphStyle(
            'SectionTitle',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor(self.COLORS['dark']),
            spaceBefore=15,
            spaceAfter=10
        )
        
        # En-tête
        header = Table([
            [Paragraph("🦠", ParagraphStyle('Logo', fontSize=30, alignment=1)), 
             Paragraph("Rapport Médical - Variole du Singe", title_style)]
        ], colWidths=[50, doc.width - 50])
        
        header.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        
        story.append(header)
        story.append(Spacer(1, 20))
        
        # Informations générales
        date_str = datetime.now().strftime("%d/%m/%Y à %H:%M")
        info_text = f"<b>Date de génération:</b> {date_str}<br/>"
        info_text += f"<b>Identifiant du rapport:</b> RAP{datetime.now().strftime('%Y%m%d%H%M')}"
        
        story.append(Paragraph(info_text, styles['Normal']))
        story.append(Spacer(1, 30))
        
        # Informations patient
        story.append(Paragraph("1. INFORMATIONS DU PATIENT", section_style))
        
        patient_table_data = [["Champ", "Valeur"]]
        for field, value in patient_data.items():
            patient_table_data.append([field, value])
        
        patient_table = Table(patient_table_data, colWidths=[150, 350])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(self.COLORS['primary'])),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        
        story.append(patient_table)
        story.append(Spacer(1, 30))
        
        # Symptômes
        story.append(Paragraph("2. SYMPTÔMES CLINIQUES", section_style))
        
        symptoms_table_data = [["Symptôme", "Présence"]]
        for symptom, presence in symptoms_data.items():
            symptoms_table_data.append([symptom, presence])
        
        symptoms_table = Table(symptoms_table_data, colWidths=[350, 150])
        symptoms_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(self.COLORS['secondary'])),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        
        story.append(symptoms_table)
        story.append(Spacer(1, 30))
        
        # Résultats
        story.append(Paragraph("3. RÉSULTATS DE L'ANALYSE", section_style))
        
        results_table_data = [
            ["Diagnostic", result_text],
            ["Probabilité", prob_text],
            ["Niveau de risque", risk_text]
        ]
        
        # Couleur selon le résultat
        if "POSITIVE" in result_text:
            result_color = colors.HexColor(self.COLORS['danger'])
        else:
            result_color = colors.HexColor(self.COLORS['success'])
        
        results_table = Table(results_table_data, colWidths=[150, 350])
        results_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(self.COLORS['dark'])),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#dee2e6')),
            ('FONTSIZE', (0, 1), (-1, -1), 11),
            ('PADDING', (0, 0), (-1, -1), 6),
            ('TEXTCOLOR', (1, 1), (1, 1), result_color),
            ('FONTNAME', (1, 1), (1, 1), 'Helvetica-Bold'),
        ]))
        
        story.append(results_table)
        story.append(Spacer(1, 30))
        
        # Conseils médicaux
        story.append(Paragraph("4. RECOMMANDATIONS MÉDICALES", section_style))
        
        advice_text = """
        <b>📋 CONSEILS GÉNÉRAUX :</b><br/>
        • Ce rapport est généré par un système d'aide au diagnostic<br/>
        • Il ne remplace pas une consultation médicale professionnelle<br/>
        • Conservez ce document pour référence médicale<br/><br/>
        
        <b>⚕️ EN CAS DE PRÉDICTION POSITIVE :</b><br/>
        • Consulter immédiatement un médecin ou un centre de santé<br/>
        • Éviter tout contact avec d'autres personnes<br/>
        • Informer les autorités sanitaires locales<br/>
        • Suivre les mesures d'isolement recommandées (14-21 jours)<br/>
        • Surveiller la température corporelle quotidiennement<br/><br/>
        
        <b>💊 TRAITEMENTS POSSIBLES :</b><br/>
        • Tecovirimat (TPOXX) - Antiviral spécifique<br/>
        • Cidofovir ou Brincidofovir en alternative<br/>
        • Vaccinia Immune Globulin pour cas sévères<br/>
        • Traitement symptomatique (paracétamol, hydratation)<br/>
        • Soins locaux des lésions cutanées<br/><br/>
        
        <b>🛡️ MESURES DE PRÉVENTION :</b><br/>
        • Éviter les contacts étroits avec personnes infectées<br/>
        • Se laver régulièrement les mains au savon<br/>
        • Utiliser des solutions hydro-alcooliques<br/>
        • Porter un masque en cas de symptômes respiratoires<br/>
        • Éviter de partager linge, vaisselle ou objets personnels<br/>
        • Désinfection régulière des surfaces<br/><br/>
        
        <b>📞 CONTACTS IMPORTANTS :</b><br/>
        • Médecin traitant : ________________<br/>
        • Centre de santé local : ________________<br/>
        • Urgences médicales : ________________<br/>
        • Santé publique locale : ________________
        """
        
        advice_para = Paragraph(advice_text, styles['Normal'])
        story.append(advice_para)
        story.append(Spacer(1, 30))
        
        # Signature
        signature_text = """
        <i>Document généré électroniquement - Signature numérique</i><br/>
        <b>Système MonkeyPox Diagnostic Assistant </b><br/>
        <font size="8">Confidentialité médicale</font>
        """
        
        story.append(Paragraph(signature_text, styles['Italic']))
        
        # Générer le PDF
        doc.build(story)
    
    def reset_form(self):
        """Réinitialise tous les champs du formulaire"""
        if messagebox.askyesno("Confirmation", 
                              "Voulez-vous réinitialiser tous les champs ?\n\n"
                              "Toutes les données saisies seront effacées."):
            
            # Réinitialiser les informations patient
            self.patient_vars['nom'].set("")
            self.patient_vars['age'].set("")
            self.patient_vars['genre'].set("Masculin")
            
            # Réinitialiser les symptômes
            for var in self.symptom_vars.values():
                var.set(0)
            
            # Réinitialiser les résultats
            self.result_var.set("👨‍⚕️ En attente d'analyse...")
            self.probability_var.set("")
            self.risk_level_var.set("")
            self.result_label.config(fg=self.COLORS['dark'])
            
            # Réinitialiser les indicateurs
            for indicator in self.symptom_indicators.values():
                indicator.config(text="● Non", fg='#95a5a6')

def main():
    """Fonction principale"""
    root = tk.Tk()
    
    # Configuration de la fenêtre
    root.resizable(False, False)
    
    # Création de l'application
    app = ModernMonkeyPoxPredictorApp(root)
    
    # Centrer la fenêtre
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    # Lancer l'application
    root.mainloop()

if __name__ == "__main__":
    main()