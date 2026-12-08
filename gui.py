"""
AI Plant Health Detector - Modern GUI Application
With Scrollable Interface, Welcome Screen, File Browser and Camera Capture
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import cv2
import json
import os
import sys
import threading
from datetime import datetime

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import PlantDetector
from src.analyzer import LeafHealthAnalyzer
from src.soil_analysis import SoilAnalyzer
from src.chatbot_backend import ChatbotBackend
from src.satellite_backend_v2 import analyze_satellite
from src.utils import get_leaf_bounding_box

class ModernPlantHealthDetector:
    """Modern GUI Application with Scrollable Interface"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🌿 Plant Health Detector")
        
        # Window size - optimized for all content
        self.root.geometry("1000x650")
        self.root.minsize(900, 580)
        self.root.configure(bg='#f0f4f8')
        
        # Colors
        self.colors = {
            'primary': '#2E7D32',
            'primary_light': '#60AD5E',
            'primary_dark': '#1B5E20',
            'secondary': '#1565C0',
            'accent': '#FF8F00',
            'success': '#43A047',
            'warning': '#FF6D00',
            'danger': '#E53935',
            'info': '#00ACC1',
            'dark': '#263238',
            'gray': '#78909C',
            'light_gray': '#ECEFF1',
            'bg': '#F0F4F8',
            'white': '#FFFFFF',
            'card_bg': '#FFFFFF',
        }
        
        # Fonts
        self.fonts = {
            'title': ('Segoe UI', 16, 'bold'),
            'heading': ('Segoe UI', 12, 'bold'),
            'subheading': ('Segoe UI', 11, 'bold'),
            'body': ('Segoe UI', 9),
            'small': ('Segoe UI', 8),
            'button': ('Segoe UI', 10, 'bold'),
            'welcome_title': ('Segoe UI', 24, 'bold'),
            'welcome_text': ('Segoe UI', 11),
        }
        
        # Variables
        self.detector = None
        self.analyzer = LeafHealthAnalyzer()
        self.soil_analyzer = SoilAnalyzer()
        self.current_image = None
        self.current_image_path = None
        self.current_health_report = None
        self.current_soil_report = None
        self.current_predicted_class = None
        self.leaf_box = None
        self.current_analysis_mode = "leaf"
        self.chat_context_summary = "No scan context available yet."
        self.chatbot = ChatbotBackend()
        self.satellite_analysis_result = None
        self.satellite_photo_image = None
        self.satellite_image_path = None
        self.gradcam_active = False
        self.original_image = None
        self.heatmap_image = None
        self.animation_id = None
        self.app_started = False
        self.gardens = []
        self.selected_garden = None
        self.chat_selected_garden = None
        
        # Show Welcome Screen first
        self.show_welcome_screen()
        
        # Load model in background
        self.root.after(500, self.load_model)
    
    def show_welcome_screen(self):
        """Display welcome screen with Start button"""
        
        # Clear any existing widgets
        for widget in self.root.winfo_children():
            widget.destroy()
        
        # Welcome frame
        welcome_frame = tk.Frame(self.root, bg=self.colors['primary'])
        welcome_frame.pack(fill=tk.BOTH, expand=True)
        
        # Center content
        center_frame = tk.Frame(welcome_frame, bg=self.colors['primary'])
        center_frame.place(relx=0.5, rely=0.4, anchor=tk.CENTER)
        
        # Logo/Icon
        icon_label = tk.Label(
            center_frame,
            text="🌿",
            font=('Segoe UI', 70),
            fg='white',
            bg=self.colors['primary']
        )
        icon_label.pack(pady=(0, 15))
        
        # Title
        title_label = tk.Label(
            center_frame,
            text="AI Plant Health Detector",
            font=self.fonts['welcome_title'],
            fg='white',
            bg=self.colors['primary']
        )
        title_label.pack()
        
        # Subtitle
        subtitle_label = tk.Label(
            center_frame,
            text="Advanced Leaf Health Analysis System",
            font=self.fonts['welcome_text'],
            fg='#C8E6C9',
            bg=self.colors['primary']
        )
        subtitle_label.pack(pady=(5, 20))
        
        # Features frame
        features_frame = tk.Frame(center_frame, bg=self.colors['primary'])
        features_frame.pack(pady=15)
        
        features = [
            "🔬 AI-Powered Disease Detection",
            "📸 Camera or File Upload Support",
            "📊 Real-time Health Analysis",
            "💡 Smart Care Recommendations"
        ]
        
        for feature in features:
            tk.Label(
                features_frame,
                text=feature,
                font=self.fonts['body'],
                fg='#E8F5E9',
                bg=self.colors['primary']
            ).pack(anchor=tk.W, pady=3)
        
        # Start Button
        start_btn = tk.Button(
            center_frame,
            text="🚀 START ANALYSIS",
            command=self.start_application,
            font=self.fonts['button'],
            bg='white',
            fg=self.colors['primary'],
            padx=35,
            pady=10,
            relief=tk.FLAT,
            cursor='hand2',
            bd=0
        )
        start_btn.pack(pady=30)
        
        # Hover effect
        def on_enter(e):
            start_btn.config(bg='#E8F5E9')
        def on_leave(e):
            start_btn.config(bg='white')
        
        start_btn.bind("<Enter>", on_enter)
        start_btn.bind("<Leave>", on_leave)
        
        # Footer
        footer_label = tk.Label(
            welcome_frame,
            text="Powered by Machine Learning | © 2024 Plant Health Detector",
            font=self.fonts['small'],
            fg='#A5D6A7',
            bg=self.colors['primary']
        )
        footer_label.pack(side=tk.BOTTOM, pady=15)
    
    def start_application(self):
        """Start the main application"""
        self.app_started = True
        
        # Clear welcome screen
        for widget in self.root.winfo_children():
            widget.destroy()
        
        # Reconfigure root
        self.root.configure(bg=self.colors['bg'])
        try:
            self.root.state('zoomed')
        except tk.TclError:
            try:
                self.root.attributes('-zoomed', True)
            except tk.TclError:
                self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")
        
        # Setup main UI without unnecessary scrolling
        self.setup_ui()
        self.load_gardens()
        
        # Animate status
        self.animate_status()
    
    def setup_ui(self):
        """Setup complete modern UI without unnecessary scrolling."""
        
        # Main container
        self.main_container = tk.Frame(self.root, bg=self.colors['bg'])
        self.main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header
        self.create_header()
        
        # Main tabbed content
        self.create_main_tabs()
        
        # Status bar (fixed at bottom)
        self.create_status_bar()
    
    def create_header(self):
        """Create header section"""
        header_frame = tk.Frame(self.main_container, height=65, bg=self.colors['primary'])
        header_frame.pack(fill=tk.X)
        header_frame.pack_propagate(False)
        
        left_frame = tk.Frame(header_frame, bg=self.colors['primary'])
        left_frame.pack(side=tk.LEFT, padx=20, pady=10)
        
        title_label = tk.Label(
            left_frame,
            text="🌿 Plant Health Detector",
            font=self.fonts['title'],
            fg=self.colors['white'],
            bg=self.colors['primary']
        )
        title_label.pack(side=tk.LEFT)
        
        subtitle_label = tk.Label(
            left_frame,
            text=" | AI-Powered Analysis",
            font=self.fonts['small'],
            fg='#A5D6A7',
            bg=self.colors['primary']
        )
        subtitle_label.pack(side=tk.LEFT, padx=5)
        
        right_frame = tk.Frame(header_frame, bg=self.colors['primary'])
        right_frame.pack(side=tk.RIGHT, padx=20, pady=10)
        
        self.model_status_label = tk.Label(
            right_frame,
            text="⚙️ Initializing...",
            font=self.fonts['small'],
            fg='#A5D6A7',
            bg=self.colors['primary']
        )
        self.model_status_label.pack()
    
    def create_main_tabs(self):
        """Create top-level main tabs for Leaf Health and My Garden."""
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('CustomMain.TNotebook', background=self.colors['bg'], borderwidth=0)
        style.configure('CustomMain.TNotebook.Tab', padding=[16, 8], font=('Segoe UI', 10, 'bold'))
        style.map('CustomMain.TNotebook.Tab', background=[('selected', self.colors['primary']), ('!selected', self.colors['light_gray'])], foreground=[('selected', self.colors['white']), ('!selected', self.colors['dark'])])
        
        self.main_notebook = ttk.Notebook(self.main_container, style='CustomMain.TNotebook')
        self.main_notebook.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        leaf_tab = tk.Frame(self.main_notebook, bg=self.colors['bg'])
        soil_tab = tk.Frame(self.main_notebook, bg=self.colors['bg'])
        garden_tab = tk.Frame(self.main_notebook, bg=self.colors['bg'])
        chat_tab = tk.Frame(self.main_notebook, bg=self.colors['bg'])
        
        self.main_notebook.add(leaf_tab, text="🍃 Leaf Health")
        self.main_notebook.add(soil_tab, text="🌱 Soil Check")
        self.main_notebook.add(garden_tab, text="🌼 My Garden")
        self.main_notebook.add(chat_tab, text="💬 Chatbot")
        satellite_tab = tk.Frame(self.main_notebook, bg=self.colors['bg'])
        self.main_notebook.add(satellite_tab, text="🛰 Satellite Info")
        
        leaf_container = tk.Frame(leaf_tab, bg=self.colors['bg'])
        leaf_container.pack(fill=tk.BOTH, expand=True)
        
        top_frame = tk.Frame(leaf_container, bg=self.colors['bg'])
        top_frame.pack(fill=tk.BOTH, expand=True)
        
        content_canvas = tk.Canvas(top_frame, bg=self.colors['bg'], highlightthickness=0)
        content_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        canvas_scroll = tk.Scrollbar(top_frame, orient=tk.VERTICAL, command=content_canvas.yview)
        canvas_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        content_canvas.configure(yscrollcommand=canvas_scroll.set)
        
        content_frame = tk.Frame(content_canvas, bg=self.colors['bg'])
        content_window = content_canvas.create_window((0, 0), window=content_frame, anchor='nw')
        
        def on_content_config(event):
            content_canvas.configure(scrollregion=content_canvas.bbox('all'))
        content_frame.bind('<Configure>', on_content_config)

        def on_canvas_resize(event):
            content_canvas.itemconfig(content_window, width=event.width)
        content_canvas.bind('<Configure>', on_canvas_resize)
        
        self.create_image_panel(content_frame)
        self.create_results_panel(content_frame)
        
        controls_parent = tk.Frame(leaf_container, bg=self.colors['bg'])
        controls_parent.pack(fill=tk.X, side=tk.BOTTOM)
        self.create_controls_panel(controls_parent)
        
        self.create_soil_tab(soil_tab)
        self.create_garden_tab(garden_tab)
        self.create_chat_tab(chat_tab)
        self.create_satellite_tab(satellite_tab)
        self.main_notebook.bind('<<NotebookTabChanged>>', self.on_main_tab_changed)
    
    def create_image_panel(self, parent):
        """Create image panel with browse option"""
        card = tk.Frame(parent, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        
        # Card header with action buttons
        card_header = tk.Frame(card, bg=self.colors['primary'], height=42)
        card_header.pack(fill=tk.X)
        card_header.pack_propagate(False)
        
        tk.Label(
            card_header,
            text="📸 IMAGE VIEWER",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['primary']
        ).pack(side=tk.LEFT, padx=12, pady=10)
        
        # Image action buttons inside header
        btn_frame = tk.Frame(card_header, bg=self.colors['primary'])
        btn_frame.pack(side=tk.RIGHT, padx=8)
        
        # Browse button
        browse_btn = tk.Button(
            btn_frame,
            text="📁 Browse",
            command=self.browse_image,
            font=self.fonts['small'],
            bg=self.colors['info'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        browse_btn.pack(side=tk.LEFT, padx=3)
        
        # Camera button
        camera_btn = tk.Button(
            btn_frame,
            text="📷 Camera",
            command=self.capture_image,
            font=self.fonts['small'],
            bg=self.colors['secondary'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        camera_btn.pack(side=tk.LEFT, padx=3)
        
        # Clear button
        clear_btn = tk.Button(
            btn_frame,
            text="🗑️ Clear",
            command=self.clear_image,
            font=self.fonts['small'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        clear_btn.pack(side=tk.LEFT, padx=3)
        
        # Canvas for image display
        canvas_container = tk.Frame(card, bg=self.colors['light_gray'])
        canvas_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.image_canvas = tk.Canvas(
            canvas_container,
            bg=self.colors['light_gray'],
            highlightthickness=1,
            highlightbackground=self.colors['gray'],
            relief=tk.FLAT,
            height=300
        )
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Placeholder text
        self.canvas_text = self.image_canvas.create_text(
            300, 150,
            text="🌿\n\nNo Image Loaded\n\nClick 'Browse' or 'Camera'",
            font=('Segoe UI', 10),
            fill='#999',
            justify=tk.CENTER
        )
        
        # Image info bar
        info_bar = tk.Frame(card, bg=self.colors['light_gray'], height=30)
        info_bar.pack(fill=tk.X, side=tk.BOTTOM)
        info_bar.pack_propagate(False)
        
        self.image_info_label = tk.Label(
            info_bar,
            text="Ready",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['light_gray']
        )
        self.image_info_label.pack(pady=5)
        
        # Final result preview card
        result_preview = tk.Frame(card, bg=self.colors['bg'], relief=tk.FLAT, bd=0)
        result_preview.pack(fill=tk.BOTH, padx=10, pady=(0, 12))
        
        preview_header = tk.Frame(result_preview, bg=self.colors['white'])
        preview_header.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            preview_header,
            text="✨ Final Result Preview",
            font=self.fonts['subheading'],
            fg=self.colors['dark'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT, padx=8, pady=6)
        
        preview_card = tk.Frame(result_preview, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        preview_card.pack(fill=tk.BOTH, expand=True)
        
        left_preview = tk.Frame(preview_card, bg=self.colors['white'])
        left_preview.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 5), pady=10)
        
        tk.Label(
            left_preview,
            text="Result Summary",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W)
        
        self.final_result_label = tk.Label(
            left_preview,
            text="No analysis yet",
            font=('Segoe UI', 14, 'bold'),
            fg=self.colors['primary'],
            bg=self.colors['white'],
            wraplength=260,
            justify=tk.LEFT
        )
        self.final_result_label.pack(anchor=tk.W, pady=(6, 4))
        
        self.final_score_label = tk.Label(
            left_preview,
            text="Score: --",
            font=self.fonts['heading'],
            fg=self.colors['success'],
            bg=self.colors['white']
        )
        self.final_score_label.pack(anchor=tk.W)
        
        self.final_status_label = tk.Label(
            left_preview,
            text="Status: --",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        )
        self.final_status_label.pack(anchor=tk.W, pady=(4, 0))
        
        right_preview = tk.Frame(preview_card, bg=self.colors['white'])
        right_preview.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 10), pady=10)
        
        tk.Label(
            right_preview,
            text="Health Graph",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W)
        
        self.analysis_graph_canvas = tk.Canvas(
            right_preview,
            width=320,
            height=140,
            bg=self.colors['light_gray'],
            highlightthickness=0
        )
        self.analysis_graph_canvas.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.draw_empty_analysis_graph()
    
    def create_soil_tab(self, parent):
        """Create the Soil Check tab with soil image analysis."""
        soil_container = tk.Frame(parent, bg=self.colors['bg'])
        soil_container.pack(fill=tk.BOTH, expand=True)

        top_frame = tk.Frame(soil_container, bg=self.colors['bg'])
        top_frame.pack(fill=tk.BOTH, expand=True)

        content_canvas = tk.Canvas(top_frame, bg=self.colors['bg'], highlightthickness=0)
        content_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        canvas_scroll = tk.Scrollbar(top_frame, orient=tk.VERTICAL, command=content_canvas.yview)
        canvas_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        content_canvas.configure(yscrollcommand=canvas_scroll.set)

        content_frame = tk.Frame(content_canvas, bg=self.colors['bg'])
        content_window = content_canvas.create_window((0, 0), window=content_frame, anchor='nw')

        def on_content_config(event):
            content_canvas.configure(scrollregion=content_canvas.bbox('all'))
        content_frame.bind('<Configure>', on_content_config)

        def on_canvas_resize(event):
            content_canvas.itemconfig(content_window, width=event.width)
        content_canvas.bind('<Configure>', on_canvas_resize)

        self.create_soil_image_panel(content_frame)
        self.create_soil_results_panel(content_frame)

        action_frame = tk.Frame(soil_container, bg=self.colors['bg'])
        action_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=15, pady=12)

        soil_analyze_btn = tk.Button(
            action_frame,
            text="🔬 Analyze Soil",
            command=self.analyze_image,
            font=self.fonts['button'],
            bg=self.colors['primary'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=20,
            pady=8
        )
        soil_analyze_btn.pack(side=tk.LEFT)

        soil_exit_btn = tk.Button(
            action_frame,
            text="❌ Exit",
            command=self.exit_app,
            font=self.fonts['button'],
            bg=self.colors['danger'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=20,
            pady=8
        )
        soil_exit_btn.pack(side=tk.RIGHT)

    def create_satellite_tab(self, parent):
        """Create the Satellite Info tab with health map preview and analysis."""
        card = tk.Frame(parent, bg=self.colors['bg'])
        card.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        top_frame = tk.Frame(card, bg=self.colors['bg'])
        top_frame.pack(fill=tk.BOTH, expand=True)

        left_card = tk.Frame(top_frame, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        left_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8), pady=0)

        left_header = tk.Frame(left_card, bg=self.colors['primary'], height=42)
        left_header.pack(fill=tk.X)
        left_header.pack_propagate(False)
        tk.Label(
            left_header,
            text="🛰 Satellite Health Map",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['primary']
        ).pack(side=tk.LEFT, padx=12)

        map_container = tk.Frame(left_card, bg=self.colors['light_gray'])
        map_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.satellite_image_canvas = tk.Canvas(
            map_container,
            bg=self.colors['light_gray'],
            highlightthickness=1,
            highlightbackground=self.colors['gray'],
            relief=tk.FLAT,
            height=360
        )
        self.satellite_image_canvas.pack(fill=tk.BOTH, expand=True)

        self.satellite_map_text = self.satellite_image_canvas.create_text(
            300, 180,
            text="🛰\n\nNo satellite image available\n\nClick Analyze Satellite",
            font=('Segoe UI', 12),
            fill='#666',
            justify=tk.CENTER
        )

        right_card = tk.Frame(top_frame, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        right_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=0)

        right_header = tk.Frame(right_card, bg=self.colors['secondary'], height=42)
        right_header.pack(fill=tk.X)
        right_header.pack_propagate(False)
        tk.Label(
            right_header,
            text="🧾 Satellite Analysis",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['secondary']
        ).pack(side=tk.LEFT, padx=12)

        details_frame = tk.Frame(right_card, bg=self.colors['white'])
        details_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.satellite_summary_label = tk.Label(
            details_frame,
            text="No analysis yet.",
            font=('Segoe UI', 14, 'bold'),
            fg=self.colors['primary'],
            bg=self.colors['white'],
            wraplength=320,
            justify=tk.LEFT
        )
        self.satellite_summary_label.pack(anchor=tk.W, pady=(0, 10))

        self.satellite_details_text = tk.Text(
            details_frame,
            height=14,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors['light_gray'],
            bg=self.colors['white']
        )
        self.satellite_details_text.pack(fill=tk.BOTH, expand=True)
        self.satellite_details_text.insert(tk.END, "Satellite-based farm health, vegetation density, water status and bare soil insights will appear here.")
        self.satellite_details_text.config(state=tk.DISABLED)

        action_frame = tk.Frame(right_card, bg=self.colors['white'])
        action_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=10, pady=12)

        self.satellite_analyze_btn = tk.Button(
            action_frame,
            text="🔬 Analyze Satellite",
            command=self.run_satellite_analysis,
            font=self.fonts['button'],
            bg=self.colors['primary'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=20,
            pady=8
        )
        self.satellite_analyze_btn.pack(side=tk.LEFT)

        self.satellite_clear_btn = tk.Button(
            action_frame,
            text="🗑️ Clear",
            command=self.clear_satellite_tab,
            font=self.fonts['button'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=20,
            pady=8
        )
        self.satellite_clear_btn.pack(side=tk.RIGHT)

    def clear_satellite_tab(self):
        self.satellite_image_canvas.delete("all")
        self.satellite_map_text = self.satellite_image_canvas.create_text(
            300, 180,
            text="🛰\n\nNo satellite image available\n\nClick Analyze Satellite",
            font=('Segoe UI', 12),
            fill='#666',
            justify=tk.CENTER
        )
        self.satellite_summary_label.config(text="No analysis yet.")
        self.satellite_details_text.config(state=tk.NORMAL)
        self.satellite_details_text.delete(1.0, tk.END)
        self.satellite_details_text.insert(tk.END, "Satellite-based farm health, vegetation density, water status and bare soil insights will appear here.")
        self.satellite_details_text.config(state=tk.DISABLED)
        self.satellite_photo_image = None

    def display_satellite_map(self, image_path):
        try:
            if not os.path.exists(image_path):
                self.satellite_summary_label.config(text="Error: Image file not found")
                return
            
            image = Image.open(image_path)
            canvas_width = self.satellite_image_canvas.winfo_width() or 580
            canvas_height = self.satellite_image_canvas.winfo_height() or 360
            
            # Use compatible resampling method
            try:
                image.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            except AttributeError:
                # Fallback for older PIL versions
                image.thumbnail((canvas_width, canvas_height), Image.LANCZOS)
            
            self.satellite_photo_image = ImageTk.PhotoImage(image)
            
            self.satellite_image_canvas.delete("all")
            self.satellite_image_canvas.create_image(
                canvas_width // 2,
                canvas_height // 2,
                image=self.satellite_photo_image,
                anchor=tk.CENTER
            )
        except Exception as e:
            print(f"Error displaying satellite map: {str(e)}")
            self.clear_satellite_tab()

    def update_satellite_tab(self, result):
        try:
            self.satellite_summary_label.config(text="Satellite analysis complete")
            details = (
                f"Health: {result['good_pct']:.1f}% good, {result['medium_pct']:.1f}% medium, {result['bad_pct']:.1f}% problem.\n"
                f"Water: {result['water_good_pct']:.1f}% adequate, {result['water_low_pct']:.1f}% low.\n"
                f"Vegetation: {result['dense_pct']:.1f}% dense, {result['medium_veg_pct']:.1f}% moderate, {result['sparse_pct']:.1f}% sparse.\n"
                f"Bare soil: {result['bare_soil_pct']:.1f}%.\n\n"
                f"Advice:\n{result['advice']}"
            )
            
            self.satellite_details_text.config(state=tk.NORMAL)
            self.satellite_details_text.delete(1.0, tk.END)
            self.satellite_details_text.insert(tk.END, details)
            self.satellite_details_text.config(state=tk.DISABLED)
            
            self.satellite_image_path = result.get('health_map_png')
            if self.satellite_image_path:
                self.display_satellite_map(self.satellite_image_path)
                
        except Exception as e:
            print(f"Error updating satellite tab: {str(e)}")
            self.satellite_summary_label.config(text=f"Error: {str(e)}")


    def run_satellite_analysis(self):
        self.update_status("Analyzing satellite data...", show_progress=True)
        self.satellite_analyze_btn.config(state=tk.DISABLED)
        self.satellite_summary_label.config(text="Satellite analysis is running...")
        self.satellite_details_text.config(state=tk.NORMAL)
        self.satellite_details_text.delete(1.0, tk.END)
        self.satellite_details_text.insert(
            tk.END,
            "Satellite data download and processing is in progress.\n\nPlease wait while the health map and analysis are generated."
        )
        self.satellite_details_text.config(state=tk.DISABLED)
        self.satellite_image_canvas.delete("all")
        self.satellite_map_text = self.satellite_image_canvas.create_text(
            300, 180,
            text="Analysing satellite info...\n\nThis may take a few minutes.",
            font=('Segoe UI', 12),
            fill='#666',
            justify=tk.CENTER
        )

        def analyze():
            try:
                result = analyze_satellite()
                self.satellite_analysis_result = result
                self.root.after(0, lambda: self.update_satellite_tab(result))
                self.root.after(0, lambda: self.update_status("Satellite analysis complete!", show_progress=False))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Satellite Analysis Failed", str(e)))
                self.root.after(0, lambda: self.update_status("Satellite analysis failed", show_progress=False))
            finally:
                self.root.after(0, lambda: self.satellite_analyze_btn.config(state=tk.NORMAL))

        threading.Thread(target=analyze, daemon=True).start()

    def create_soil_image_panel(self, parent):
        """Create the soil image panel with image viewer and controls."""
        card = tk.Frame(parent, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        card_header = tk.Frame(card, bg=self.colors['primary'], height=42)
        card_header.pack(fill=tk.X)
        card_header.pack_propagate(False)

        tk.Label(
            card_header,
            text="📸 SOIL IMAGE VIEWER",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['primary']
        ).pack(side=tk.LEFT, padx=12, pady=10)

        btn_frame = tk.Frame(card_header, bg=self.colors['primary'])
        btn_frame.pack(side=tk.RIGHT, padx=8)

        browse_btn = tk.Button(
            btn_frame,
            text="📁 Browse",
            command=self.browse_image,
            font=self.fonts['small'],
            bg=self.colors['info'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        browse_btn.pack(side=tk.LEFT, padx=3)

        camera_btn = tk.Button(
            btn_frame,
            text="📷 Camera",
            command=self.capture_image,
            font=self.fonts['small'],
            bg=self.colors['secondary'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        camera_btn.pack(side=tk.LEFT, padx=3)

        clear_btn = tk.Button(
            btn_frame,
            text="🗑️ Clear",
            command=self.clear_image,
            font=self.fonts['small'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor='hand2'
        )
        clear_btn.pack(side=tk.LEFT, padx=3)

        canvas_container = tk.Frame(card, bg=self.colors['light_gray'])
        canvas_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.soil_image_canvas = tk.Canvas(
            canvas_container,
            bg=self.colors['light_gray'],
            highlightthickness=1,
            highlightbackground=self.colors['gray'],
            relief=tk.FLAT,
            height=300
        )
        self.soil_image_canvas.pack(fill=tk.BOTH, expand=True)

        self.soil_canvas_text = self.soil_image_canvas.create_text(
            300, 150,
            text="🌱\n\nNo Soil Image Loaded\n\nClick 'Browse' or 'Camera'",
            font=('Segoe UI', 10),
            fill='#999',
            justify=tk.CENTER
        )

        info_bar = tk.Frame(card, bg=self.colors['light_gray'], height=30)
        info_bar.pack(fill=tk.X, side=tk.BOTTOM)
        info_bar.pack_propagate(False)

        self.soil_image_info_label = tk.Label(
            info_bar,
            text="Ready",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['light_gray']
        )
        self.soil_image_info_label.pack(pady=5)

    def create_soil_results_panel(self, parent):
        """Create the soil results panel."""
        card = tk.Frame(parent, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))

        card_header = tk.Frame(card, bg=self.colors['secondary'], height=42)
        card_header.pack(fill=tk.X)
        card_header.pack_propagate(False)

        tk.Label(
            card_header,
            text="🔬 SOIL ANALYSIS RESULTS",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['secondary']
        ).pack(pady=10)

        preview_frame = tk.Frame(card, bg=self.colors['white'])
        preview_frame.pack(fill=tk.X, padx=10, pady=(10, 0))

        tk.Label(
            preview_frame,
            text="Soil Summary",
            font=self.fonts['subheading'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W, pady=(0, 6))

        self.soil_summary_label = tk.Label(
            preview_frame,
            text="No analysis yet",
            font=('Segoe UI', 14, 'bold'),
            fg=self.colors['primary'],
            bg=self.colors['white'],
            wraplength=320,
            justify=tk.LEFT
        )
        self.soil_summary_label.pack(anchor=tk.W, pady=(0, 8))

        self.soil_subtitle_label = tk.Label(
            preview_frame,
            text="Moisture and soil type results will appear here.",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white'],
            wraplength=320,
            justify=tk.LEFT
        )
        self.soil_subtitle_label.pack(anchor=tk.W)

        style = ttk.Style()
        style.configure('Soil.TNotebook', background=self.colors['white'], borderwidth=0)
        style.configure('Soil.TNotebook.Tab', padding=[10, 3], font=('Segoe UI', 9))
        style.map('Soil.TNotebook.Tab', background=[('selected', self.colors['secondary']), ('!selected', self.colors['light_gray'])])

        self.soil_notebook = ttk.Notebook(card, style='Soil.TNotebook')
        self.soil_notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        moisture_tab = tk.Frame(self.soil_notebook, bg=self.colors['white'])
        self.soil_notebook.add(moisture_tab, text="💧 Moisture")
        type_tab = tk.Frame(self.soil_notebook, bg=self.colors['white'])
        self.soil_notebook.add(type_tab, text="🌾 Soil Type")
        details_tab = tk.Frame(self.soil_notebook, bg=self.colors['white'])
        self.soil_notebook.add(details_tab, text="🔍 Details")
        tips_tab = tk.Frame(self.soil_notebook, bg=self.colors['white'])
        self.soil_notebook.add(tips_tab, text="💡 Tips")

        self.soil_moisture_label = tk.Label(
            moisture_tab,
            text="--",
            font=self.fonts['subheading'],
            fg=self.colors['primary'],
            bg=self.colors['white'],
            wraplength=320,
            justify=tk.LEFT
        )
        self.soil_moisture_label.pack(anchor=tk.W, padx=12, pady=14)

        self.soil_moisture_confidence = tk.Label(
            moisture_tab,
            text="Confidence: --",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        )
        self.soil_moisture_confidence.pack(anchor=tk.W, padx=12)

        self.soil_type_label = tk.Label(
            type_tab,
            text="--",
            font=self.fonts['subheading'],
            fg=self.colors['primary'],
            bg=self.colors['white'],
            wraplength=320,
            justify=tk.LEFT
        )
        self.soil_type_label.pack(anchor=tk.W, padx=12, pady=14)

        self.soil_type_confidence = tk.Label(
            type_tab,
            text="Confidence: --",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        )
        self.soil_type_confidence.pack(anchor=tk.W, padx=12)

        details_frame = tk.Frame(details_tab, bg=self.colors['white'])
        details_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.soil_details_text = tk.Text(
            details_frame,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=10,
            pady=10,
            height=10
        )
        self.soil_details_text.pack(fill=tk.BOTH, expand=True)

        tips_frame = tk.Frame(tips_tab, bg=self.colors['white'])
        tips_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.soil_recommend_text = tk.Text(
            tips_frame,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg='#F1F8E9',
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=12,
            pady=12,
            height=10
        )
        self.soil_recommend_text.pack(fill=tk.BOTH, expand=True)

    def on_main_tab_changed(self, event):
        selected = self.main_notebook.tab(self.main_notebook.select(), "text")
        if "Soil" in selected:
            self.current_analysis_mode = "soil"
            self.analyze_btn.config(text="🔬 ANALYZE SOIL")
        else:
            self.current_analysis_mode = "leaf"
            self.analyze_btn.config(text="🔬 ANALYZE")
        self.clear_results()

    def get_current_image_canvas(self):
        return self.soil_image_canvas if self.current_analysis_mode == "soil" else self.image_canvas

    def get_current_canvas_text(self):
        return self.soil_canvas_text if self.current_analysis_mode == "soil" else self.canvas_text

    def get_current_image_info_label(self):
        return self.soil_image_info_label if self.current_analysis_mode == "soil" else self.image_info_label

    def create_garden_tab(self, parent):
        """Create the My Garden tab with saved gardens and entry form."""
        garden_container = tk.Frame(parent, bg=self.colors['bg'])
        garden_container.pack(fill=tk.BOTH, expand=True)

        tab_header = tk.Frame(garden_container, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        tab_header.pack(fill=tk.X, padx=15, pady=(0, 10))
        tk.Label(
            tab_header,
            text="🌼 My Garden",
            font=self.fonts['heading'],
            fg=self.colors['primary'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT, padx=12, pady=12)

        top_frame = tk.Frame(garden_container, bg=self.colors['bg'])
        top_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 0))

        content_canvas = tk.Canvas(top_frame, bg=self.colors['bg'], highlightthickness=0)
        content_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        canvas_scroll = tk.Scrollbar(top_frame, orient=tk.VERTICAL, command=content_canvas.yview)
        canvas_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        content_canvas.configure(yscrollcommand=canvas_scroll.set)

        scroll_content = tk.Frame(content_canvas, bg=self.colors['bg'])
        canvas_window = content_canvas.create_window((0, 0), window=scroll_content, anchor='nw')

        def update_scroll_region(event):
            content_canvas.configure(scrollregion=content_canvas.bbox('all'))
        scroll_content.bind('<Configure>', update_scroll_region)

        def resize_canvas(event):
            content_canvas.itemconfig(canvas_window, width=event.width)
        content_canvas.bind('<Configure>', resize_canvas)

        tab_frame = tk.Frame(scroll_content, bg=self.colors['bg'])
        tab_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = tk.Frame(tab_frame, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8), pady=8)

        tk.Label(
            left_frame,
            text="Saved Gardens",
            font=self.fonts['subheading'],
            fg=self.colors['dark'],
            bg=self.colors['white']
        ).pack(anchor=tk.W, padx=12, pady=(12, 6))

        list_frame = tk.Frame(left_frame, bg=self.colors['white'])
        list_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.garden_listbox = tk.Listbox(
            list_frame,
            font=self.fonts['body'],
            activestyle='dotbox',
            selectbackground=self.colors['primary_light'],
            selectforeground='white',
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=self.colors['light_gray']
        )
        self.garden_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.garden_listbox.bind('<<ListboxSelect>>', self.on_garden_select)

        list_scroll = tk.Scrollbar(list_frame, command=self.garden_listbox.yview)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.garden_listbox.config(yscrollcommand=list_scroll.set)

        self.garden_status_label = tk.Label(
            left_frame,
            text="Saved gardens: 0",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        )
        self.garden_status_label.pack(anchor=tk.W, padx=12, pady=(0, 12))

        self.garden_detail_text = tk.Text(
            left_frame,
            height=10,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            state=tk.DISABLED,
            padx=10,
            pady=10
        )
        self.garden_detail_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        right_frame = tk.Frame(tab_frame, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=8)

        form_header = tk.Label(
            right_frame,
            text="New Garden Entry",
            font=self.fonts['subheading'],
            fg=self.colors['dark'],
            bg=self.colors['white']
        )
        form_header.pack(anchor=tk.W, padx=12, pady=(12, 6))

        self.garden_name_var = tk.StringVar()
        self.garden_location_var = tk.StringVar()
        self.garden_crop_var = tk.StringVar()
        self.garden_lat_var = tk.StringVar()
        self.garden_lon_var = tk.StringVar()

        def create_labeled_entry(parent, label_text, variable):
            frame = tk.Frame(parent, bg=self.colors['white'])
            frame.pack(fill=tk.X, padx=12, pady=6)
            tk.Label(
                frame,
                text=label_text,
                font=self.fonts['body'],
                fg=self.colors['gray'],
                bg=self.colors['white']
            ).pack(anchor=tk.W)
            entry = tk.Entry(
                frame,
                textvariable=variable,
                font=self.fonts['body'],
                bg=self.colors['light_gray'],
                fg=self.colors['dark'],
                relief=tk.FLAT,
                bd=0,
                insertbackground=self.colors['dark']
            )
            entry.pack(fill=tk.X, pady=6)
            return entry

        create_labeled_entry(right_frame, "Garden Name", self.garden_name_var)

        location_frame = tk.Frame(right_frame, bg=self.colors['white'])
        location_frame.pack(fill=tk.X, padx=12, pady=6)
        tk.Label(
            location_frame,
            text="Location(Zila)",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W)

        location_entry_frame = tk.Frame(location_frame, bg=self.colors['white'])
        location_entry_frame.pack(fill=tk.X, pady=6)
        self.location_entry = tk.Entry(
            location_entry_frame,
            textvariable=self.garden_location_var,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            bd=0,
            insertbackground=self.colors['dark']
        )
        self.location_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)

        attach_location_button = tk.Button(
            location_entry_frame,
            text="📍 Attach GPS",
            command=self.attach_location,
            font=self.fonts['small'],
            bg=self.colors['secondary'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=10,
            pady=5
        )
        attach_location_button.pack(side=tk.RIGHT, padx=(8, 0))

        coord_frame = tk.Frame(location_frame, bg=self.colors['white'])
        coord_frame.pack(fill=tk.X, pady=(0, 2))
        tk.Label(
            coord_frame,
            text="Lat:",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT)
        tk.Label(
            coord_frame,
            textvariable=self.garden_lat_var,
            font=self.fonts['small'],
            fg=self.colors['dark'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT, padx=(4, 18))
        tk.Label(
            coord_frame,
            text="Lon:",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT)
        tk.Label(
            coord_frame,
            textvariable=self.garden_lon_var,
            font=self.fonts['small'],
            fg=self.colors['dark'],
            bg=self.colors['white']
        ).pack(side=tk.LEFT, padx=(4, 0))

        create_labeled_entry(right_frame, "Crop / Plant", self.garden_crop_var)

        desc_frame = tk.Frame(right_frame, bg=self.colors['white'])
        desc_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)
        tk.Label(
            desc_frame,
            text="Description",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W)
        self.garden_description_text = tk.Text(
            desc_frame,
            height=5,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.garden_description_text.pack(fill=tk.BOTH, expand=True, pady=6)

        notes_frame = tk.Frame(right_frame, bg=self.colors['white'])
        notes_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 6))
        tk.Label(
            notes_frame,
            text="Additional Notes",
            font=self.fonts['body'],
            fg=self.colors['gray'],
            bg=self.colors['white']
        ).pack(anchor=tk.W)
        self.garden_notes_text = tk.Text(
            notes_frame,
            height=5,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.garden_notes_text.pack(fill=tk.BOTH, expand=True, pady=6)

        bottom_frame = tk.Frame(garden_container, bg=self.colors['bg'])
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=15, pady=12)

        delete_button = tk.Button(
            bottom_frame,
            text="🗑️ Delete Selected",
            command=self.delete_selected_garden,
            font=self.fonts['button'],
            bg=self.colors['danger'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=18,
            pady=10
        )
        delete_button.pack(side=tk.LEFT)

        clear_button = tk.Button(
            bottom_frame,
            text="🧹 Clear Form",
            command=self.clear_garden_form,
            font=self.fonts['button'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=18,
            pady=10
        )
        clear_button.pack(side=tk.RIGHT, padx=(0, 8))

        save_button = tk.Button(
            bottom_frame,
            text="💾 Save Garden",
            command=self.save_new_garden,
            font=self.fonts['button'],
            bg=self.colors['success'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=18,
            pady=10
        )
        save_button.pack(side=tk.RIGHT, padx=(0, 8))

    def delete_selected_garden(self):
        if self.selected_garden is None:
            messagebox.showwarning('No selection', 'Please select a garden first.')
            return
        if not messagebox.askyesno('Delete Garden', f"Delete garden '{self.selected_garden.get('name', '')}'?"):
            return
        try:
            file_path = self.selected_garden.get('_file_path')
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            messagebox.showerror('Error', f'Could not delete garden file: {e}')
            return
        removed_path = self.selected_garden.get('_file_path')
        self.gardens = [g for g in self.gardens if g.get('_file_path') != removed_path]
        if self.chat_selected_garden and self.chat_selected_garden.get('_file_path') == removed_path:
            self.chat_selected_garden = None
            self.update_chat_selected_garden_label()
        self.selected_garden = None
        self.refresh_garden_list()
        self.garden_detail_text.config(state=tk.NORMAL)
        self.garden_detail_text.delete(1.0, tk.END)
        self.garden_detail_text.config(state=tk.DISABLED)
        self.update_status('✅ Garden deleted')

    def create_results_panel(self, parent):
        """Create results panel with tabs"""
        card = tk.Frame(parent, bg=self.colors['white'], relief=tk.FLAT, bd=1)
        card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))
        
        card_header = tk.Frame(card, bg=self.colors['secondary'], height=42)
        card_header.pack(fill=tk.X)
        card_header.pack_propagate(False)
        
        tk.Label(
            card_header,
            text="🔬 ANALYSIS RESULTS",
            font=self.fonts['heading'],
            fg=self.colors['white'],
            bg=self.colors['secondary']
        ).pack(pady=10)
        
        # Notebook for tabs
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Custom.TNotebook', background=self.colors['white'], borderwidth=0)
        style.configure('Custom.TNotebook.Tab', padding=[10, 3], font=('Segoe UI', 9))
        style.map('Custom.TNotebook.Tab', background=[('selected', self.colors['secondary']), ('!selected', self.colors['light_gray'])])
        
        self.notebook = ttk.Notebook(card, style='Custom.TNotebook')
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        
        # Create tabs
        self.disease_tab = self.create_disease_tab()
        self.notebook.add(self.disease_tab, text="🦠 Disease")
        
        self.health_tab = self.create_health_tab()
        self.notebook.add(self.health_tab, text="📊 Health")
        
        self.details_tab = self.create_details_tab()
        self.notebook.add(self.details_tab, text="🔍 Details")
        
        self.recommend_tab = self.create_recommend_tab()
        self.notebook.add(self.recommend_tab, text="💡 Tips")
    
    def create_disease_tab(self):
        """Create disease detection tab"""
        tab = tk.Frame(self.notebook, bg=self.colors['white'])
        
        disease_card = tk.Frame(tab, bg=self.colors['card_bg'], relief=tk.FLAT)
        disease_card.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Disease name
        name_frame = tk.Frame(disease_card, bg=self.colors['card_bg'])
        name_frame.pack(fill=tk.X, pady=(0, 10))
        
        tk.Label(
            name_frame,
            text="🌿 Detected Disease",
            font=self.fonts['subheading'],
            fg=self.colors['gray'],
            bg=self.colors['card_bg']
        ).pack(anchor=tk.W)
        
        self.disease_name_label = tk.Label(
            name_frame,
            text="--",
            font=('Segoe UI', 22, 'bold'),
            fg=self.colors['primary'],
            bg=self.colors['card_bg']
        )
        self.disease_name_label.pack(anchor=tk.W, pady=(5, 0))
        
        # Separator
        separator = tk.Frame(disease_card, bg=self.colors['light_gray'], height=1)
        separator.pack(fill=tk.X, pady=8)
        
        # Confidence
        conf_frame = tk.Frame(disease_card, bg=self.colors['card_bg'])
        conf_frame.pack(fill=tk.X, pady=8)
        
        tk.Label(
            conf_frame,
            text="📊 Confidence Level",
            font=self.fonts['subheading'],
            fg=self.colors['gray'],
            bg=self.colors['card_bg']
        ).pack(anchor=tk.W)
        
        self.confidence_meter = ttk.Progressbar(
            conf_frame,
            length=350,
            mode='determinate'
        )
        self.confidence_meter.pack(pady=8)
        
        self.confidence_label = tk.Label(
            conf_frame,
            text="0%",
            font=('Segoe UI', 16, 'bold'),
            fg=self.colors['primary'],
            bg=self.colors['card_bg']
        )
        self.confidence_label.pack(anchor=tk.W)
        
        # Advice box
        advice_frame = tk.Frame(disease_card, bg='#E8F5E9', relief=tk.FLAT, bd=1)
        advice_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        tk.Label(
            advice_frame,
            text="💊 Immediate Advice",
            font=self.fonts['subheading'],
            fg=self.colors['primary'],
            bg='#E8F5E9'
        ).pack(anchor=tk.W, padx=12, pady=(10, 5))
        
        self.advice_text = tk.Text(
            advice_frame,
            height=5,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg='#E8F5E9',
            fg=self.colors['dark'],
            borderwidth=0,
            relief=tk.FLAT
        )
        self.advice_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))
        
        return tab
    
    def create_health_tab(self):
        """Create health metrics tab"""
        tab = tk.Frame(self.notebook, bg=self.colors['white'])
        
        # Score circle
        score_frame = tk.Frame(tab, bg=self.colors['white'])
        score_frame.pack(pady=15)
        
        self.score_canvas = tk.Canvas(
            score_frame,
            width=100,
            height=100,
            bg=self.colors['white'],
            highlightthickness=0
        )
        self.score_canvas.pack()
        
        self.score_canvas.create_oval(8, 8, 92, 92, outline=self.colors['primary'], width=3)
        self.score_value = self.score_canvas.create_text(
            50, 50,
            text="--",
            font=('Segoe UI', 18, 'bold'),
            fill=self.colors['primary']
        )
        
        self.health_status_label = tk.Label(
            score_frame,
            text="Status: --",
            font=self.fonts['heading'],
            fg=self.colors['primary'],
            bg=self.colors['white']
        )
        self.health_status_label.pack(pady=3)
        
        # Metrics grid
        metrics_frame = tk.Frame(tab, bg=self.colors['white'])
        metrics_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=8)
        
        metrics = [
            ("🎨 Color Health", "color_health"),
            ("🔬 Texture Health", "texture_health"),
            ("⚠️ Damage Health", "damage_health"),
            ("💧 Water Status", "water_status"),
            ("🌱 Nitrogen", "nitrogen"),
            ("🥔 Potassium", "potassium"),
            ("🔷 Magnesium", "magnesium"),
            ("🍃 Chlorophyll", "chlorophyll")
        ]
        
        self.metric_labels = {}
        for i, (name, key) in enumerate(metrics):
            row = i // 2
            col = i % 2
            
            frame = tk.Frame(metrics_frame, bg=self.colors['light_gray'], relief=tk.FLAT, bd=1)
            frame.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")
            
            tk.Label(
                frame,
                text=name,
                font=self.fonts['small'],
                fg=self.colors['gray'],
                bg=self.colors['light_gray']
            ).pack(anchor=tk.W, padx=10, pady=(10, 3))
            
            label = tk.Label(
                frame,
                text="--",
                font=self.fonts['subheading'],
                fg=self.colors['primary'],
                bg=self.colors['light_gray']
            )
            label.pack(anchor=tk.W, padx=10, pady=(0, 10))
            
            self.metric_labels[key] = label
            
            metrics_frame.grid_columnconfigure(col, weight=1)
        
        return tab
    
    def create_details_tab(self):
        """Create detailed analysis tab"""
        tab = tk.Frame(self.notebook, bg=self.colors['white'])
        
        text_frame = tk.Frame(tab, bg=self.colors['white'])
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.details_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.details_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(text_frame, command=self.details_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.details_text.config(yscrollcommand=scrollbar.set)
        
        return tab
    
    def create_recommend_tab(self):
        """Create recommendations tab"""
        tab = tk.Frame(self.notebook, bg=self.colors['white'])
        
        # Urgent actions
        urgent_frame = tk.Frame(tab, bg='#FFEBEE', relief=tk.FLAT, bd=1)
        urgent_frame.pack(fill=tk.X, padx=10, pady=(10, 8))
        
        tk.Label(
            urgent_frame,
            text="⚠️ URGENT ACTIONS",
            font=self.fonts['subheading'],
            fg=self.colors['danger'],
            bg='#FFEBEE'
        ).pack(anchor=tk.W, padx=12, pady=(10, 5))
        
        self.urgent_text = tk.Text(
            urgent_frame,
            height=2,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg='#FFEBEE',
            fg=self.colors['danger'],
            relief=tk.FLAT,
            borderwidth=0
        )
        self.urgent_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))
        
        # Regular recommendations
        rec_frame = tk.Frame(tab, bg=self.colors['white'])
        rec_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        
        tk.Label(
            rec_frame,
            text="💡 CARE RECOMMENDATIONS",
            font=self.fonts['subheading'],
            fg=self.colors['primary'],
            bg=self.colors['white']
        ).pack(anchor=tk.W, pady=(0, 8))
        
        self.recommend_text = tk.Text(
            rec_frame,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg='#F1F8E9',
            fg=self.colors['dark'],
            relief=tk.FLAT,
            padx=12,
            pady=12
        )
        self.recommend_text.pack(fill=tk.BOTH, expand=True)
        
        rec_scroll = tk.Scrollbar(self.recommend_text)
        rec_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.recommend_text.config(yscrollcommand=rec_scroll.set)
        rec_scroll.config(command=self.recommend_text.yview)
        
        return tab
    
    def create_chat_tab(self, parent):
        """Create chatbot tab for plant help and scan-based advice"""
        header = tk.Frame(parent, bg=self.colors['bg'])
        header.pack(fill=tk.X, padx=12, pady=(12, 6))
        tk.Label(
            header,
            text="🌱 Plant Health Chatbot",
            font=self.fonts['subheading'],
            fg=self.colors['dark'],
            bg=self.colors['bg']
        ).pack(side=tk.LEFT)

        self.chat_status_label = tk.Label(
            header,
            text="AI assistant ready.",
            font=self.fonts['small'],
            fg=self.colors['gray'],
            bg=self.colors['bg']
        )
        self.chat_status_label.pack(side=tk.RIGHT)

        selection_frame = tk.Frame(parent, bg=self.colors['bg'])
        selection_frame.pack(fill=tk.X, padx=12, pady=(0, 8))

        self.chat_selected_garden_label = tk.Label(
            selection_frame,
            text="Selected Garden: None",
            font=self.fonts['body'],
            fg=self.colors['dark'],
            bg=self.colors['bg']
        )
        self.chat_selected_garden_label.pack(side=tk.LEFT)

        select_garden_btn = tk.Button(
            selection_frame,
            text="📂 Select Saved Garden",
            command=self.open_select_garden_dialog,
            font=self.fonts['small'],
            bg=self.colors['secondary'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=10,
            pady=6
        )
        select_garden_btn.pack(side=tk.RIGHT, padx=(0, 8))

        clear_selection_btn = tk.Button(
            selection_frame,
            text="❌ Clear Selection",
            command=self.clear_chat_garden_selection,
            font=self.fonts['small'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            cursor='hand2',
            padx=10,
            pady=6
        )
        clear_selection_btn.pack(side=tk.RIGHT, padx=(0, 8))

        chat_frame = tk.Frame(parent, bg=self.colors['light_gray'], relief=tk.FLAT, bd=1)
        chat_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        chat_frame.pack_propagate(False)

        self.chat_display = tk.Text(
            chat_frame,
            wrap=tk.WORD,
            font=self.fonts['body'],
            bg='white',
            fg=self.colors['dark'],
            state=tk.DISABLED,
            height=16,
            padx=12,
            pady=12,
            relief=tk.FLAT
        )
        self.chat_display.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)

        chat_scroll = tk.Scrollbar(chat_frame, command=self.chat_display.yview)
        chat_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_display.config(yscrollcommand=chat_scroll.set)

        input_frame = tk.Frame(parent, bg=self.colors['white'])
        input_frame.pack(fill=tk.X, padx=12, pady=(0, 12))

        self.chat_entry = tk.Entry(
            input_frame,
            font=self.fonts['body'],
            bg=self.colors['light_gray'],
            fg=self.colors['dark'],
            relief=tk.FLAT
        )
        self.chat_entry.pack(fill=tk.X, side=tk.LEFT, expand=True, padx=(0, 8), pady=8)
        self.chat_entry.bind("<Return>", lambda event: self.send_chat_message())

        self.chat_send_btn = tk.Button(
            input_frame,
            text="Send",
            font=self.fonts['button'],
            bg=self.colors['secondary'],
            fg='white',
            relief=tk.FLAT,
            padx=16,
            pady=8,
            cursor='hand2',
            command=self.send_chat_message
        )
        self.chat_send_btn.pack(side=tk.RIGHT)

        self.append_chat_message(
            "assistant",
            "Hello! I am your plant health chatbot. Ask me about the current scan, plant symptoms, watering, nutrients, or general care."
        )
    
    def create_controls_panel(self, parent):
        """Create control panel with analyze and save buttons"""
        controls_frame = tk.Frame(parent, bg=self.colors['white'], height=55)
        controls_frame.pack(fill=tk.X, side=tk.BOTTOM)
        controls_frame.pack_propagate(False)
        
        button_style = {
            'font': self.fonts['button'],
            'padx': 20,
            'pady': 6,
            'relief': tk.FLAT,
            'cursor': 'hand2'
        }
        
        # Analyze button
        self.analyze_btn = tk.Button(
            controls_frame,
            text="🔬 ANALYZE",
            command=self.analyze_image,
            bg=self.colors['primary'],
            fg='white',
            state=tk.DISABLED,
            **button_style
        )
        self.analyze_btn.pack(side=tk.LEFT, padx=(40, 10), pady=10)
        
        # Save Report button
        self.save_btn = tk.Button(
            controls_frame,
            text="💾 SAVE REPORT",
            command=self.save_report,
            bg=self.colors['success'],
            fg='white',
            state=tk.DISABLED,
            **button_style
        )
        self.save_btn.pack(side=tk.LEFT, padx=10, pady=10)

        # Grad-CAM toggle button
        self.gradcam_btn = tk.Button(
            controls_frame,
            text="🔍 See hitmap",
            command=self.toggle_gradcam,
            bg=self.colors['gray'],
            fg='white',
            state=tk.DISABLED,
            **button_style
        )
        self.gradcam_btn.pack(side=tk.LEFT, padx=10, pady=10)
        
        # Exit button
        exit_btn = tk.Button(
            controls_frame,
            text="❌ EXIT",
            command=self.exit_app,
            bg=self.colors['danger'],
            fg='white',
            **button_style
        )
        exit_btn.pack(side=tk.RIGHT, padx=40, pady=10)
    
    def create_status_bar(self):
        """Create status bar (fixed at bottom, not scrolling)"""
        status_frame = tk.Frame(self.root, bg=self.colors['dark'], height=28)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="✅ Ready - Load an image",
            font=self.fonts['small'],
            fg='#A5D6A7',
            bg=self.colors['dark'],
            anchor=tk.W
        )
        self.status_label.pack(side=tk.LEFT, padx=12, pady=4)
        
        self.progress_indicator = tk.Label(
            status_frame,
            text="",
            font=self.fonts['small'],
            fg='#FFD54F',
            bg=self.colors['dark']
        )
        self.progress_indicator.pack(side=tk.RIGHT, padx=12)
    
    def animate_status(self):
        """Animate status bar"""
        if not self.app_started:
            return
        
        dots = [".", "..", "...", ".."]
        if hasattr(self, 'dot_index'):
            self.dot_index = (self.dot_index + 1) % len(dots)
        else:
            self.dot_index = 0
        
        if "Loading" in self.status_label.cget('text'):
            current = self.status_label.cget('text').split('.')[0]
            self.status_label.config(text=f"{current}{dots[self.dot_index]}")
        
        self.animation_id = self.root.after(500, self.animate_status)
    
    def load_model(self):
        """Load ML model in background"""
        def load():
            try:
                self.detector = PlantDetector()
                self.soil_analyzer.load_models()
                if self.detector and self.detector.is_ready() and self.soil_analyzer.is_loaded:
                    if self.app_started:
                        self.root.after(0, lambda: self.model_status_label.config(text="✅ Models Ready", fg='#A5D6A7'))
                        self.root.after(0, lambda: self.update_status("✅ Models ready"))
                elif self.detector and self.detector.is_ready():
                    if self.app_started:
                        self.root.after(0, lambda: self.model_status_label.config(text="⚠️ Leaf ready, Soil unavailable", fg='#FFD54F'))
                        self.root.after(0, lambda: self.update_status("⚠️ Leaf model ready, soil model unavailable"))
                elif self.soil_analyzer.is_loaded:
                    if self.app_started:
                        self.root.after(0, lambda: self.model_status_label.config(text="⚠️ Soil ready, Leaf unavailable", fg='#FFD54F'))
                        self.root.after(0, lambda: self.update_status("⚠️ Soil model ready, leaf model unavailable"))
            except Exception:
                pass
        
        threading.Thread(target=load, daemon=True).start()
    
    def browse_image(self):
        """Browse and load image from file system"""
        title = "Select Soil Image" if self.current_analysis_mode == "soil" else "Select Plant Leaf Image"
        file_path = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.JPG *.JPEG"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.current_image = cv2.imread(file_path)
            self.leaf_box = None
            self.current_soil_report = None
            self.current_health_report = None
            self.display_image(self.current_image, self.get_current_image_canvas(), self.get_current_canvas_text())
            info_label = self.get_current_image_info_label()
            if info_label:
                info_label.config(text=os.path.basename(file_path))
            self.update_status(f"✅ Loaded: {os.path.basename(file_path)}")
            self.analyze_btn.config(state=tk.NORMAL)
            self.save_btn.config(state=tk.DISABLED)
    
    def capture_image(self):
        """Capture image from camera"""
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                messagebox.showerror("Camera Error", "Cannot open camera!")
                return
            
            self.update_status("📷 Camera ready - Press 'c' to capture, 'q' to quit", show_progress=True)
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                display = frame.copy()
                cv2.putText(display, "Press 'c' to capture, 'q' to quit", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("Camera", display)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('c'):
                    self.current_image = frame
                    self.current_image_path = None
                    self.current_soil_report = None
                    self.current_health_report = None
                    self.display_image(frame, self.get_current_image_canvas(), self.get_current_canvas_text())
                    info_label = self.get_current_image_info_label()
                    if info_label:
                        info_label.config(text="Captured from camera")
                    self.update_status("✅ Image captured!")
                    self.analyze_btn.config(state=tk.NORMAL)
                    self.save_btn.config(state=tk.DISABLED)
                    break
                elif key == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
            self.update_status("Ready", show_progress=False)
            
        except Exception as e:
            messagebox.showerror("Error", f"Camera error: {e}")
            self.update_status(f"❌ Error: {e}", show_progress=False)
    
    def clear_image(self):
        """Clear current image and results"""
        self.current_image = None
        self.current_image_path = None
        self.current_health_report = None
        self.current_soil_report = None
        self.current_predicted_class = None
        
        for canvas, text_id, placeholder in [
            (getattr(self, 'image_canvas', None), getattr(self, 'canvas_text', None), "🌿\n\nNo Image Loaded\n\nClick 'Browse' or 'Camera'"),
            (getattr(self, 'soil_image_canvas', None), getattr(self, 'soil_canvas_text', None), "🌱\n\nNo Soil Image Loaded\n\nClick 'Browse' or 'Camera'")
        ]:
            if canvas is not None:
                canvas.delete("all")
                canvas.create_text(
                    300, 150,
                    text=placeholder,
                    font=('Segoe UI', 10),
                    fill='#999',
                    justify=tk.CENTER
                )
        
        # Clear results
        self.clear_results()
        
        self.image_info_label.config(text="Ready")
        if hasattr(self, 'soil_image_info_label'):
            self.soil_image_info_label.config(text="Ready")
        self.update_status("✅ Cleared")
        self.analyze_btn.config(state=tk.DISABLED)
        self.save_btn.config(state=tk.DISABLED)
        if hasattr(self, 'gradcam_btn'):
            self.gradcam_btn.config(state=tk.DISABLED, text="🔍 See hitmap", bg=self.colors['gray'])
    
    def display_image(self, image, canvas=None, canvas_text=None):
        """Display image on the provided canvas."""
        if image is None:
            return
        canvas = canvas or self.image_canvas
        canvas_text = canvas_text or self.canvas_text
        canvas.update_idletasks()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width <= 1:
            canvas_width = 400
            canvas_height = 300
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image_rgb, (new_w, new_h))
        self.photo_image = ImageTk.PhotoImage(image=Image.fromarray(resized))
        
        canvas.delete("all")
        x = (canvas_width - new_w) // 2
        y = (canvas_height - new_h) // 2
        canvas.create_image(x, y, anchor=tk.NW, image=self.photo_image)

        if self.current_analysis_mode == "leaf" and self.current_health_report is not None:
            overlay_text = f"{self.disease_name_label.cget('text')} | {self.confidence_label.cget('text')}"
            overlay_width = min(new_w - 20, 320)
            overlay_x = x + 12
            overlay_y = y + new_h - 70
            canvas.create_rectangle(
                overlay_x,
                overlay_y,
                overlay_x + overlay_width,
                overlay_y + 48,
                fill='#000000',
                outline=''
            )
            canvas.create_text(
                overlay_x + 8,
                overlay_y + 10,
                anchor=tk.NW,
                text=overlay_text,
                font=('Segoe UI', 10, 'bold'),
                fill='white'
            )
            canvas.create_text(
                overlay_x + 8,
                overlay_y + 28,
                anchor=tk.NW,
                text=f"Status: {self.health_status_label.cget('text').replace('Status: ', '')}",
                font=('Segoe UI', 9),
                fill='white'
            )

        if self.current_analysis_mode == "leaf" and self.leaf_box is not None and canvas is self.image_canvas:
            leaf_x, leaf_y, leaf_w, leaf_h = self.leaf_box
            box_x = int(x + leaf_x * scale)
            box_y = int(y + leaf_y * scale)
            box_w = int(leaf_w * scale)
            box_h = int(leaf_h * scale)
            canvas.create_rectangle(
                box_x,
                box_y,
                box_x + box_w,
                box_y + box_h,
                outline='#43A047',
                width=3
            )
            canvas.create_text(
                box_x + 5,
                box_y + 5,
                anchor=tk.NW,
                text='Leaf region',
                font=('Segoe UI', 9, 'bold'),
                fill='#43A047'
            )

    def generate_heatmap(self, image):
        """Generate a real Grad-CAM heatmap overlay from the YOLO classifier."""
        if image is None or self.detector is None:
            return None

        class_id = getattr(self, 'current_predicted_class', None)
        heatmap = self.detector.get_gradcam_heatmap(image, class_id=class_id, overlay_alpha=0.5)
        return heatmap if heatmap is not None else None

    def toggle_gradcam(self):
        """Toggle between the normal image and the generated heatmap."""
        if self.current_image is None or self.gradcam_btn['state'] == tk.DISABLED:
            return

        if not self.gradcam_active:
            if self.original_image is None:
                self.original_image = self.current_image.copy()
            if self.heatmap_image is None:
                self.heatmap_image = self.generate_heatmap(self.original_image)
            if self.heatmap_image is not None:
                self.display_image(self.heatmap_image)
                self.gradcam_active = True
                self.gradcam_btn.config(text="❌ See real image", bg=self.colors['secondary'])
        else:
            if self.original_image is not None:
                self.display_image(self.original_image)
            self.gradcam_active = False
            self.gradcam_btn.config(text="🔍 See hitmap", bg=self.colors['accent'])

    def draw_health_graph(self, health):
        """Draw a simple horizontal bar graph for health metrics"""
        self.analysis_graph_canvas.delete("all")
        graph_width = int(self.analysis_graph_canvas.winfo_width() or 320)
        graph_height = int(self.analysis_graph_canvas.winfo_height() or 140)
        padding = 12
        bar_height = 16
        spacing = 20
        metrics = [
            ("Color", health['color_health_score'], self.colors['secondary']),
            ("Texture", health['texture_health_score'], self.colors['accent']),
            ("Damage", 100 - health['damage_health_score'], self.colors['danger'])
        ]
        max_bar = graph_width - padding * 2 - 80
        for idx, (label, value, color) in enumerate(metrics):
            y = padding + idx * spacing
            self.analysis_graph_canvas.create_text(
                padding,
                y,
                anchor=tk.NW,
                text=label,
                font=self.fonts['small'],
                fill=self.colors['dark']
            )
            bar_x = padding + 70
            bar_y = y
            self.analysis_graph_canvas.create_rectangle(
                bar_x,
                bar_y,
                bar_x + max_bar,
                bar_y + bar_height,
                fill='#E0E0E0',
                outline=''
            )
            filled_width = int(max_bar * max(0, min(value, 100)) / 100)
            self.analysis_graph_canvas.create_rectangle(
                bar_x,
                bar_y,
                bar_x + filled_width,
                bar_y + bar_height,
                fill=color,
                outline=''
            )
            self.analysis_graph_canvas.create_text(
                bar_x + max_bar + 8,
                y,
                anchor=tk.NW,
                text=f"{value:.0f}%",
                font=self.fonts['small'],
                fill=self.colors['dark']
            )
    
    def draw_empty_analysis_graph(self):
        """Draw a placeholder graph when no analysis is available."""
        self.analysis_graph_canvas.delete("all")
        graph_width = int(self.analysis_graph_canvas.winfo_width() or 320)
        graph_height = int(self.analysis_graph_canvas.winfo_height() or 140)
        self.analysis_graph_canvas.create_text(
            graph_width // 2,
            graph_height // 2,
            text="No health data yet",
            font=self.fonts['subheading'],
            fill=self.colors['gray']
        )

    def update_final_result_preview(self, disease_info, confidence, health_report):
        """Update the final result preview section after analysis"""
        score = health_report['health']['overall_health_score']
        self.final_result_label.config(
            text=f"{disease_info['name']} ({confidence:.1f}% confidence)"
        )
        self.final_score_label.config(text=f"Score: {score:.0f}/100")
        if score >= 80:
            status = "Excellent"
            status_color = self.colors['success']
        elif score >= 60:
            status = "Good"
            status_color = self.colors['primary']
        elif score >= 40:
            status = "Fair"
            status_color = self.colors['warning']
        else:
            status = "Poor"
            status_color = self.colors['danger']
        self.final_status_label.config(text=f"Status: {status}", fg=status_color)
        self.update_chat_context_summary(disease_info, confidence, health_report)
        self.draw_health_graph(health_report['health'])
    
    def append_chat_message(self, sender, message):
        """Append a message to the chatbot display."""
        self.chat_display.config(state=tk.NORMAL)
        if sender == "user":
            self.chat_display.insert(tk.END, f"You: {message}\n\n")
        else:
            self.chat_display.insert(tk.END, f"PlantBot: {message}\n\n")
        self.chat_display.see(tk.END)
        self.chat_display.config(state=tk.DISABLED)

    def update_chat_context_summary(self, disease_info, confidence, health_report):
        """Update chat context from the latest scan results."""
        if disease_info is None or health_report is None:
            self.chat_context_summary = "No scan context available yet."
            return

        health = health_report['health']
        water = health_report.get('water', {})
        nutrients = health_report.get('nutrients', {})
        damage = health_report.get('damage', {})

        self.chat_context_summary = (
            f"Latest plant scan: disease={disease_info['name']}, confidence={confidence:.1f}%. "
            f"Overall health score={health['overall_health_score']:.1f}/100, "
            f"water status={water.get('water_status', 'unknown')}, "
            f"nitrogen={nutrients.get('nitrogen_status', 'unknown')}, "
            f"damage severity={damage.get('damage_severity', 'unknown')}.")

    def update_chat_selected_garden_label(self):
        selected_text = "None"
        if self.chat_selected_garden:
            selected_text = f"{self.chat_selected_garden.get('name','Unnamed Garden')} ({self.chat_selected_garden.get('location','No location')})"
        self.chat_selected_garden_label.config(text=f"Selected Garden: {selected_text}")

    def get_chat_garden_location(self):
        if self.chat_selected_garden:
            location = self.chat_selected_garden.get('location', '').strip()
            return location if location else None
        return None

    def get_chat_garden_description(self):
        if self.chat_selected_garden:
            description = self.chat_selected_garden.get('description', '').strip()
            notes = self.chat_selected_garden.get('notes', '').strip()
            parts = []
            if description:
                parts.append(description)
            if notes:
                parts.append(notes)
            return " | ".join(parts) if parts else None
        return None

    def open_select_garden_dialog(self):
        if not self.gardens:
            messagebox.showinfo('No gardens', 'No saved gardens are available. Please save a garden first.')
            return

        dialog = tk.Toplevel(self.root)
        dialog.title('Select Saved Garden')
        dialog.geometry('420x320')
        dialog.transient(self.root)
        dialog.grab_set()

        listbox = tk.Listbox(dialog, font=self.fonts['body'], activestyle='dotbox')
        listbox.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 6))
        for garden in self.gardens:
            listbox.insert(tk.END, garden.get('name', 'Unnamed Garden'))

        def choose_garden():
            selection = listbox.curselection()
            if not selection:
                messagebox.showwarning('Select Garden', 'Please select a garden from the list.')
                return
            index = selection[0]
            self.chat_selected_garden = self.gardens[index]
            self.update_chat_selected_garden_label()
            dialog.destroy()

        choose_btn = tk.Button(
            dialog,
            text='Select Garden',
            command=choose_garden,
            font=self.fonts['button'],
            bg=self.colors['primary'],
            fg='white',
            relief=tk.FLAT,
            padx=12,
            pady=8,
            cursor='hand2'
        )
        choose_btn.pack(side=tk.RIGHT, padx=(0, 12), pady=(0, 12))

        cancel_btn = tk.Button(
            dialog,
            text='Cancel',
            command=dialog.destroy,
            font=self.fonts['button'],
            bg=self.colors['gray'],
            fg='white',
            relief=tk.FLAT,
            padx=12,
            pady=8,
            cursor='hand2'
        )
        cancel_btn.pack(side=tk.RIGHT, padx=(0, 8), pady=(0, 12))

    def clear_chat_garden_selection(self):
        self.chat_selected_garden = None
        self.update_chat_selected_garden_label()

    def send_chat_message(self):
        """Send user text to chatbot backend."""
        user_text = self.chat_entry.get().strip()
        if not user_text:
            return

        self.chat_entry.delete(0, tk.END)
        self.append_chat_message("user", user_text)
        self.chat_send_btn.config(state=tk.DISABLED)
        self.chat_status_label.config(text="Thinking...", fg=self.colors['accent'])

        def fetch_response():
            response = self.chatbot.send_message(
                user_text,
                self.chat_context_summary,
                garden_location=self.get_chat_garden_location(),
                garden_description=self.get_chat_garden_description(),
            )
            self.root.after(0, lambda: self.append_chat_message("assistant", response))
            self.root.after(0, lambda: self.chat_send_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.chat_status_label.config(text="AI assistant ready.", fg=self.colors['gray']))

        threading.Thread(target=fetch_response, daemon=True).start()

    def analyze_image(self):
        """Analyze the loaded image for the active tab."""
        if self.current_image is None:
            messagebox.showwarning("Warning", "Please load or capture an image first!")
            return

        if self.current_analysis_mode == "soil":
            return self.analyze_soil_image()

        return self.analyze_leaf_image()

    def analyze_leaf_image(self):
        """Analyze leaf image using disease and health models."""
        if not self.detector or not self.detector.is_ready():
            messagebox.showwarning("Warning", "Leaf model not ready!")
            return

        self.update_status("🔬 Analyzing leaf image...", show_progress=True)
        self.analyze_btn.config(state=tk.DISABLED)

        def analyze():
            try:
                class_id, confidence = self.detector.predict(self.current_image)
                disease_info = self.detector.get_disease_info(class_id)
                health_report = self.analyzer.get_full_report(self.current_image)
                self.current_health_report = health_report
                self.current_soil_report = None
                self.current_predicted_class = class_id
                self.leaf_box = get_leaf_bounding_box(self.current_image)
                self.original_image = self.current_image.copy()
                self.heatmap_image = None
                self.gradcam_active = False

                if health_report['health']['color_health_score'] >= 80:
                    class_id = 0
                    confidence = health_report['health']['color_health_score']
                    disease_info = self.detector.get_disease_info(0)

                self.root.after(0, lambda: self.update_results(disease_info, confidence, health_report))
                self.root.after(0, lambda: self.update_status("✅ Leaf analysis complete!", show_progress=False))
                self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.save_btn.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.gradcam_btn.config(state=tk.NORMAL, bg=self.colors['accent']))
            except Exception as e:
                self.root.after(0, lambda: self.update_status(f"❌ Error: {e}", show_progress=False))
                self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))

        threading.Thread(target=analyze, daemon=True).start()

    def analyze_soil_image(self):
        """Analyze soil image using soil moisture and soil type models."""
        if not self.soil_analyzer or not self.soil_analyzer.is_loaded:
            messagebox.showwarning("Warning", "Soil model not ready!")
            return

        self.update_status("🔬 Analyzing soil image...", show_progress=True)
        self.analyze_btn.config(state=tk.DISABLED)

        def analyze():
            try:
                soil_report = self.soil_analyzer.analyze_soil(self.current_image)
                self.current_soil_report = soil_report
                self.current_health_report = None
                self.current_predicted_class = None
                self.leaf_box = None
                self.original_image = self.current_image.copy()
                self.heatmap_image = None
                self.gradcam_active = False

                self.root.after(0, lambda: self.update_soil_results(soil_report))
                self.root.after(0, lambda: self.update_status("✅ Soil analysis complete!", show_progress=False))
                self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))
                self.root.after(0, lambda: self.save_btn.config(state=tk.NORMAL))
            except Exception as e:
                self.root.after(0, lambda: self.update_status(f"❌ Error: {e}", show_progress=False))
                self.root.after(0, lambda: self.analyze_btn.config(state=tk.NORMAL))

        threading.Thread(target=analyze, daemon=True).start()
    
    def update_results(self, disease_info, confidence, health_report):
        """Update all result tabs"""
        
        # Disease tab
        self.disease_name_label.config(text=disease_info['name'])
        self.confidence_meter['value'] = confidence
        self.confidence_label.config(text=f"{confidence:.1f}%")
        self.advice_text.delete(1.0, tk.END)
        self.advice_text.insert(1.0, disease_info['advice'])
        
        # Health tab
        health = health_report['health']
        score = health['overall_health_score']
        self.score_canvas.itemconfig(self.score_value, text=f"{score:.0f}")
        
        if score >= 80:
            status = "EXCELLENT"
            color = self.colors['success']
        elif score >= 60:
            status = "GOOD"
            color = self.colors['primary']
        elif score >= 40:
            status = "FAIR"
            color = self.colors['warning']
        else:
            status = "POOR"
            color = self.colors['danger']
        
        self.health_status_label.config(text=f"Status: {status}", fg=color)
        
        # Metrics
        self.metric_labels['color_health'].config(text=f"{health['color_health_score']:.0f}/100")
        self.metric_labels['texture_health'].config(text=f"{health['texture_health_score']:.0f}/100")
        self.metric_labels['damage_health'].config(text=f"{health['damage_health_score']:.0f}/100")
        
        water = health_report['water']
        self.metric_labels['water_status'].config(text=water['water_level'])
        
        nutrients = health_report['nutrients']
        self.metric_labels['nitrogen'].config(text=nutrients['nitrogen_status'][:20])
        self.metric_labels['potassium'].config(text=nutrients['potassium_status'][:20])
        self.metric_labels['magnesium'].config(text=nutrients['magnesium_status'][:20])
        self.metric_labels['chlorophyll'].config(text=nutrients['chlorophyll_level'])
        
        # Details tab
        details = self.generate_details_text(disease_info, confidence, health_report)
        self.details_text.delete(1.0, tk.END)
        self.details_text.insert(1.0, details)
        
        # Final preview card
        self.update_final_result_preview(disease_info, confidence, health_report)
        
        # Recommendations tab
        rec = health_report['recommendations']
        
        if isinstance(rec, dict) and rec.get('has_urgent'):
            urgent_text = "\n".join([f"⚠️ {a}" for a in rec.get('urgent_actions', [])])
            self.urgent_text.delete(1.0, tk.END)
            self.urgent_text.insert(1.0, urgent_text)
        else:
            self.urgent_text.delete(1.0, tk.END)
            self.urgent_text.insert(1.0, "✓ No urgent actions")

        # Refresh the displayed image so the leaf region box appears after analysis
        if self.current_image is not None:
            self.display_image(self.current_image)
        
        if isinstance(rec, dict):
            rec_list = rec.get('recommendations', [])
        elif isinstance(rec, list):
            rec_list = rec
        else:
            rec_list = [str(rec)]
        
        rec_text = "\n\n".join([f"{i+1}. {r}" for i, r in enumerate(rec_list)])
        self.recommend_text.delete(1.0, tk.END)
        self.recommend_text.insert(1.0, rec_text)

    def update_soil_results(self, soil_report):
        """Update the soil result panels after soil analysis."""
        self.soil_summary_label.config(text=soil_report.get('summary', 'No analysis yet'))
        self.soil_subtitle_label.config(text=soil_report.get('soil_condition', ''))
        self.soil_moisture_label.config(text=soil_report.get('moisture_label', '--'))
        self.soil_moisture_confidence.config(text=f"Confidence: {soil_report.get('moisture_confidence', '--')}%")
        self.soil_type_label.config(text=soil_report.get('soil_type_label', '--'))
        self.soil_type_confidence.config(text=f"Confidence: {soil_report.get('soil_type_confidence', '--')}%")

        self.soil_details_text.delete(1.0, tk.END)
        for key, value in soil_report.get('details', {}).items():
            self.soil_details_text.insert(tk.END, f"{key}: {value}\n")

        self.soil_recommend_text.delete(1.0, tk.END)
        self.soil_recommend_text.insert(tk.END, "\n".join(soil_report.get('recommendations', [])))

    def generate_details_text(self, disease_info, confidence, health_report):
        """Generate detailed report text"""
        damage = health_report['damage']
        nutrients = health_report['nutrients']
        water = health_report['water']
        env = health_report['environment']
        diseases = health_report['diseases']
        health = health_report['health']
        
        text = f"""
╔══════════════════════════════════════════════════════════╗
║              DETAILED ANALYSIS REPORT                    ║
╚══════════════════════════════════════════════════════════╝

📋 BASIC INFO
   • Disease: {disease_info['name']}
   • Confidence: {confidence:.1f}%
   • Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

🩺 HEALTH METRICS
   • Overall: {health['overall_health_score']:.1f}/100
   • Color: {health['color_health_score']:.1f}/100
   • Texture: {health['texture_health_score']:.1f}/100
   • Damage: {health['damage_health_score']:.1f}/100

⚠️ DAMAGE
   • Brown Spots: {damage['brown_spots_percentage']}%
   • Yellow Areas: {damage['yellow_areas_percentage']}%
   • Powdery Mildew: {damage['powdery_mildew_percentage']}%
   • Holes: {damage['hole_count']}
   • Severity: {damage['damage_severity']}

🥬 NUTRIENTS
   • Nitrogen: {nutrients['nitrogen_status']}
   • Phosphorus: {nutrients['phosphorus_status']}
   • Potassium: {nutrients['potassium_status']}
   • Magnesium: {nutrients['magnesium_status']}
   • Chlorophyll: {nutrients['chlorophyll_level']}

💧 WATER
   • Status: {water['water_status']}
   • Level: {water['water_level']}

🌍 ENVIRONMENT
   • Light: {env['light_condition']}
   • Temperature: {env['temperature_stress']}

🦠 DETECTED
"""
        for disease in diseases['detected_diseases'][:3]:
            text += f"   • {disease}\n"
        
        return text
    
    def generate_soil_report_text(self, soil_report):
        """Generate text report for soil analysis."""
        details = soil_report.get('details', {})
        recommendations = soil_report.get('recommendations', [])
        report_lines = [
            "SOIL ANALYSIS REPORT",
            "====================",
            f"Soil type: {soil_report.get('soil_type_label', '--')}",
            f"Soil type confidence: {soil_report.get('soil_type_confidence', '--')}%",
            f"Moisture: {soil_report.get('moisture_label', '--')}",
            f"Moisture confidence: {soil_report.get('moisture_confidence', '--')}%",
            "",
            f"Summary: {soil_report.get('summary', '--')}",
            "",
            "Details:",
        ]
        for key, value in details.items():
            report_lines.append(f"  • {key}: {value}")
        report_lines.append("")
        report_lines.append("Recommendations:")
        for recommendation in recommendations:
            report_lines.append(f"  • {recommendation}")
        report_lines.append("")
        report_lines.append(f"Advice: {soil_report.get('advice', '--')}")
        return "\n".join(report_lines)
    
    def save_report(self):
        """Save report to file"""
        if self.current_analysis_mode == "soil":
            if self.current_soil_report is None:
                messagebox.showwarning("Warning", "No soil analysis to save!")
                return
            report_text = self.generate_soil_report_text(self.current_soil_report)
            default_name = f"soil_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        else:
            if self.current_health_report is None:
                messagebox.showwarning("Warning", "No analysis to save!")
                return
            disease_name = self.disease_name_label.cget('text')
            confidence = self.confidence_label.cget('text').replace('%', '')
            report_text = self.generate_details_text(
                {'name': disease_name, 'advice': self.advice_text.get(1.0, tk.END).strip()},
                float(confidence),
                self.current_health_report
            )
            default_name = f"plant_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt")],
            initialfile=default_name
        )
        
        if file_path:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            messagebox.showinfo("Success", f"Report saved!")
            self.update_status(f"✅ Saved: {os.path.basename(file_path)}")
    
    def clear_results(self):
        """Clear all result tabs"""
        self.disease_name_label.config(text="--")
        self.confidence_meter['value'] = 0
        self.confidence_label.config(text="0%")
        self.advice_text.delete(1.0, tk.END)
        
        self.score_canvas.itemconfig(self.score_value, text="--")
        self.health_status_label.config(text="Status: --", fg=self.colors['primary'])
        for key in self.metric_labels:
            self.metric_labels[key].config(text="--")
        
        self.final_result_label.config(text="No analysis yet")
        self.final_score_label.config(text="Score: --")
        self.final_status_label.config(text="Status: --")
        self.draw_empty_analysis_graph()
        
        self.details_text.delete(1.0, tk.END)
        self.urgent_text.delete(1.0, tk.END)
        self.recommend_text.delete(1.0, tk.END)
        if hasattr(self, 'soil_summary_label'):
            self.soil_summary_label.config(text="No analysis yet")
        if hasattr(self, 'soil_subtitle_label'):
            self.soil_subtitle_label.config(text="Moisture and soil type results will appear here.")
        if hasattr(self, 'soil_moisture_label'):
            self.soil_moisture_label.config(text="--")
        if hasattr(self, 'soil_moisture_confidence'):
            self.soil_moisture_confidence.config(text="Confidence: --")
        if hasattr(self, 'soil_type_label'):
            self.soil_type_label.config(text="--")
        if hasattr(self, 'soil_type_confidence'):
            self.soil_type_confidence.config(text="Confidence: --")
        if hasattr(self, 'soil_details_text'):
            self.soil_details_text.delete(1.0, tk.END)
        if hasattr(self, 'soil_recommend_text'):
            self.soil_recommend_text.delete(1.0, tk.END)
        self.gradcam_active = False
        self.original_image = None
        self.heatmap_image = None
        if hasattr(self, 'gradcam_btn'):
            self.gradcam_btn.config(state=tk.DISABLED, text="🔍 See hitmap", bg=self.colors['gray'])
    
    def update_status(self, message, show_progress=False):
        """Update status bar"""
        if not self.app_started:
            return
        self.status_label.config(text=message)
        if show_progress:
            self.progress_indicator.config(text="⏳")
            self.root.after(2000, lambda: self.progress_indicator.config(text=""))
        else:
            self.progress_indicator.config(text="")

    def ensure_gardens_folder(self):
        """Ensure gardens folder exists for local storage."""
        gardens_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'gardens')
        os.makedirs(gardens_dir, exist_ok=True)
        return gardens_dir

    def load_gardens(self):
        """Load saved garden entries from data/gardens."""
        gardens_dir = self.ensure_gardens_folder()
        self.gardens = []
        for filename in os.listdir(gardens_dir):
            if filename.lower().endswith('.json'):
                filepath = os.path.join(gardens_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        garden = json.load(f)
                        garden['_file_path'] = filepath
                        self.gardens.append(garden)
                except Exception:
                    pass
        self.gardens.sort(key=lambda g: g.get('name', '').lower())
        self.refresh_garden_list()

    def refresh_garden_list(self):
        """Refresh the garden listbox content."""
        if hasattr(self, 'garden_listbox'):
            self.garden_listbox.delete(0, tk.END)
            for garden in self.gardens:
                self.garden_listbox.insert(tk.END, garden.get('name', 'Unnamed Garden'))
            self.garden_status_label.config(text=f"Saved gardens: {len(self.gardens)}")

    def on_garden_select(self, event):
        selection = event.widget.curselection()
        if not selection:
            return
        index = selection[0]
        self.selected_garden = self.gardens[index]
        self.chat_selected_garden = self.selected_garden
        self.update_chat_selected_garden_label()
        self.display_selected_garden()

    def display_selected_garden(self):
        if self.selected_garden is None:
            return
        content = (
            f"Garden: {self.selected_garden.get('name', '')}\n"
            f"Location: {self.selected_garden.get('location', '')}\n"
            f"Latitude: {self.selected_garden.get('latitude', '')}\n"
            f"Longitude: {self.selected_garden.get('longitude', '')}\n"
            f"Crop: {self.selected_garden.get('crop', '')}\n"
            f"Created: {self.selected_garden.get('created_at', '')}\n\n"
            f"Description:\n{self.selected_garden.get('description', '')}\n\n"
            f"Notes:\n{self.selected_garden.get('notes', '')}\n"
        )
        self.garden_detail_text.config(state=tk.NORMAL)
        self.garden_detail_text.delete(1.0, tk.END)
        self.garden_detail_text.insert(tk.END, content)
        self.garden_detail_text.config(state=tk.DISABLED)

    def save_new_garden(self):
        name = self.garden_name_var.get().strip()
        location = self.garden_location_var.get().strip()
        crop = self.garden_crop_var.get().strip()
        description = self.garden_description_text.get(1.0, tk.END).strip()
        notes = self.garden_notes_text.get(1.0, tk.END).strip()

        if not name:
            messagebox.showwarning("Validation", "Please enter a garden name.")
            return

        gardens_dir = self.ensure_gardens_folder()
        safe_name = ''.join(c for c in name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        filename = f"garden_{safe_name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        file_path = os.path.join(gardens_dir, filename)

        garden_data = {
            'name': name,
            'location': location,
            'latitude': self.garden_lat_var.get().strip(),
            'longitude': self.garden_lon_var.get().strip(),
            'crop': crop,
            'description': description,
            'notes': notes,
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'file_name': filename
        }

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(garden_data, f, ensure_ascii=False, indent=2)
            self.gardens.append({**garden_data, '_file_path': file_path})
            self.gardens.sort(key=lambda g: g.get('name', '').lower())
            self.refresh_garden_list()
            self.clear_garden_form()
            self.update_status('✅ Garden saved locally')
            messagebox.showinfo('Saved', 'Garden entry saved to data/gardens')
        except Exception as e:
            messagebox.showerror('Error', f'Unable to save garden: {e}')

    def clear_garden_form(self):
        self.garden_name_var.set('')
        self.garden_location_var.set('')
        self.garden_lat_var.set('')
        self.garden_lon_var.set('')
        self.garden_crop_var.set('')
        self.garden_description_text.delete(1.0, tk.END)
        self.garden_notes_text.delete(1.0, tk.END)

    def attach_location(self):
        location = self.get_location_from_gps()
        if location:
            formatted = f"{location['city']}, {location['region']}, {location['country']}"
            self.garden_location_var.set(formatted)
            self.garden_lat_var.set(str(location.get('lat', '')))
            self.garden_lon_var.set(str(location.get('lon', '')))
            messagebox.showinfo(
                'Location Attached',
                f"GPS attached: {formatted}\nLat: {location.get('lat', '')}, Lon: {location.get('lon', '')}"
            )
            return

        manual = simpledialog.askstring('Location', 'GPS attach failed. Enter location manually:')
        if manual:
            self.garden_location_var.set(manual.strip())
            manual_lat = simpledialog.askstring('Latitude', 'Enter latitude if available:')
            manual_lon = simpledialog.askstring('Longitude', 'Enter longitude if available:')
            if manual_lat:
                self.garden_lat_var.set(manual_lat.strip())
            if manual_lon:
                self.garden_lon_var.set(manual_lon.strip())

    def get_location_from_gps(self):
        try:
            import urllib.request
            with urllib.request.urlopen('https://ipapi.co/json/', timeout=5) as response:
                if response.status == 200:
                    data = json.loads(response.read().decode('utf-8'))
                    return {
                        'city': data.get('city', 'Unknown'),
                        'region': data.get('region', 'Unknown'),
                        'country': data.get('country_name', 'Unknown'),
                        'lat': data.get('latitude'),
                        'lon': data.get('longitude')
                    }
        except Exception:
            pass
        return None
    
    def exit_app(self):
        """Exit the application"""
        if messagebox.askyesno("Exit", "Are you sure?"):
            if self.animation_id:
                self.root.after_cancel(self.animation_id)
            self.root.quit()
            self.root.destroy()


def main():
    root = tk.Tk()
    app = ModernPlantHealthDetector(root)
    root.mainloop()


if __name__ == "__main__":
    main()