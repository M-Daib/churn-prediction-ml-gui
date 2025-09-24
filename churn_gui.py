import tkinter as tk
from tkinter import ttk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

# Model imports (will be used later)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
# from keras.api.models import Sequential # Placeholder for now

# --- Global Variables ---
df_original = None
df_processed = None
df_model_ready = None # For model predictions

# Color palettes from visualizationdata.py
palettes = [
    ["#000000", "#0000FF"],  # Black + Blue
    ["#8e44ad", "#f1c40f"],  # Purple + yellow
    ["#1abc9c", "#34495e"],  # Teal + navy
    ["#d35400", "#7f8c8d"],  # Orange + grey
    ["#c0392b", "#27ae60"],  # Red + green
    ["#2980b9", "#f39c12"]   # Blue + orange
]
sns.set_style("whitegrid")

# --- Preprocessing ---
def load_and_preprocess_data(file_path):
    global df_original, df_processed, df_model_ready
    try:
        df = pd.read_csv(file_path)
        df_original = df.copy()

        # --- Preprocessing for visualizations (df_processed) ---
        df_vis = df.copy()
        df_vis["TotalCharges"] = pd.to_numeric(df_vis["TotalCharges"], errors="coerce")
        df_vis["TotalCharges"] = df_vis["TotalCharges"].fillna(0)
        df_vis["SeniorCitizen"] = df_vis["SeniorCitizen"].map({0: "No", 1: "Yes"})
        df_vis["Churn"] = df_vis["Churn"].map({"Yes": 1, "No": 0}) # Important for hue

        df_vis["TenureGroup"] = pd.cut(df_vis["tenure"], 
                                   bins=[-1, 12, 24, 36, 48, 60, np.inf],
                                   labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61+"], right=True)
        df_vis["MonthlyChargesGroup"] = pd.cut(df_vis["MonthlyCharges"], 
                                         bins=[0, 30, 60, 90, np.inf],
                                         labels=["0-30", "31-60", "61-90", "91+"], right=False)
        df_vis["TotalChargesGroup"] = pd.cut(df_vis["TotalCharges"], 
                                       bins=[-1, 1000, 2000, 3000, 4000, 5000, np.inf],
                                       labels=["0-1k", "1-2k", "2-3k", "3-4k", "4-5k", "5k+"], right=True)
        df_processed = df_vis

        # --- Preprocessing for models (df_model_ready) ---
        # This needs to replicate the exact preprocessing used in models.ipynb, 
        # including handling of 'WA_Fn-UseC_-Telco-Customer-Churn_Clean.csv' logic.
        # For now, a simplified version or placeholder for future development.
        df_mod = df_original.copy()
        df_mod["TotalCharges"] = pd.to_numeric(df_mod["TotalCharges"], errors="coerce")
        # CustomerID is not dropped here as it might be useful for display, but not for training
        # df_mod.drop(["customerID"], axis=1, inplace=True)
        mean_total_charges = df_mod["TotalCharges"].mean()
        df_mod["TotalCharges"].fillna(mean_total_charges, inplace=True)
        # df_mod.replace(" ", np.nan, inplace=True) # Already handled by to_numeric coerce for TotalCharges
        # df_mod.dropna(inplace=True) # Careful with dropna, might lose too much data if other columns have NaNs
        
        # Example: map Churn for target variable
        if "Churn" in df_mod.columns:
            df_mod["Churn_encoded"] = df_mod["Churn"].map({"Yes": 1, "No": 0})

        df_model_ready = df_mod # This will be further processed before training/prediction

        messagebox.showinfo("Success", "Data loaded and preprocessed successfully!")
        return True
    except Exception as e:
        messagebox.showerror("Error", f"Failed to load or preprocess data: {e}")
        df_original = None
        df_processed = None
        df_model_ready = None
        return False

# --- GUI Structure ---
class ChurnApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Telco Customer Churn Analysis GUI")
        self.geometry("1200x800") # Increased size

        menubar = tk.Menu(self)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="Load CSV Data", command=self.load_csv)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=filemenu)
        self.config(menu=menubar)

        self.notebook = ttk.Notebook(self)
        self.tab_visuals = ttk.Frame(self.notebook)
        self.tab_predict = ttk.Frame(self.notebook)
        self.tab_performance = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_visuals, text="Visualizations")
        self.notebook.add(self.tab_predict, text="Churn Prediction")
        self.notebook.add(self.tab_performance, text="Model Performance")
        self.notebook.pack(expand=True, fill="both", padx=10, pady=10)

        self.setup_visuals_tab()
        self.setup_predict_tab()
        self.setup_performance_tab()

    def load_csv(self):
        file_path = filedialog.askopenfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if file_path:
            if load_and_preprocess_data(file_path):
                self.refresh_visuals_tab()
                # self.refresh_predict_tab() # Call when predict tab is ready
                # self.refresh_performance_tab() # Call when performance tab is ready
            
    def setup_visuals_tab(self):
        # Main frame for this tab
        main_visual_frame = ttk.Frame(self.tab_visuals)
        main_visual_frame.pack(fill=tk.BOTH, expand=True)

        # Top frame for controls
        self.plot_selection_frame = ttk.Frame(main_visual_frame)
        self.plot_selection_frame.pack(pady=10, fill=tk.X)

        # Bottom frame for plot display (canvas)
        self.plot_display_frame = ttk.Frame(main_visual_frame)
        self.plot_display_frame.pack(expand=True, fill="both", pady=5)
        
        # Initial message
        self.no_data_visual_label = ttk.Label(self.plot_display_frame, text="Load data using File > Load CSV Data to see visualizations.")
        self.no_data_visual_label.pack(pady=20)

    def refresh_visuals_tab(self):
        if hasattr(self, "no_data_visual_label") and self.no_data_visual_label.winfo_exists():
            self.no_data_visual_label.destroy()

        for widget in self.plot_selection_frame.winfo_children():
            widget.destroy()
        for widget in self.plot_display_frame.winfo_children():
            widget.destroy()

        if df_processed is not None:
            plot_options = [
                "Overall Churn Distribution", 
                "Churn by Demographics",
                "Churn by Services",
                "Churn by Contract & Payment",
                "Churn by Tenure Group",
                "Tenure Distribution by Churn",
                "Churn by Monthly Charges Group",
                "Monthly Charges by Churn (Boxplot)",
                "Churn by Total Charges Group",
                "Correlation Heatmap",
                "Pairplot of Numerical Features",
                "Churn Rate by Internet Service",
                "Churn Rate by Contract",
                "Churn Rate by Payment Method",
                "Churn Rate by Tenure Group"
            ]
            self.selected_plot = tk.StringVar(value=plot_options[0])
            plot_label = ttk.Label(self.plot_selection_frame, text="Select Plot:")
            plot_label.pack(side=tk.LEFT, padx=(10,5))
            plot_dropdown = ttk.Combobox(self.plot_selection_frame, textvariable=self.selected_plot, values=plot_options, state="readonly", width=40)
            plot_dropdown.pack(side=tk.LEFT, padx=5)
            plot_dropdown.bind("<<ComboboxSelected>>", self.display_selected_plot)
            self.display_selected_plot() # Display default plot
        else:
            self.no_data_visual_label = ttk.Label(self.plot_display_frame, text="Load data using File > Load CSV Data to see visualizations.")
            self.no_data_visual_label.pack(pady=20)

    def display_selected_plot(self, event=None):
        if df_processed is None: return

        for widget in self.plot_display_frame.winfo_children():
            widget.destroy() # Clear previous plot/canvas

        plot_name = self.selected_plot.get()
        fig = None # Initialize fig
        
        try:
            if plot_name == "Overall Churn Distribution":
                fig, ax = plt.subplots(figsize=(7, 5))
                df_processed["Churn"].value_counts().plot.pie(autopct="%1.1f%%", 
                                                            colors=palettes[0], labels=["No Churn", "Churn"], ax=ax)
                ax.set_title("Overall Customer Churn Distribution")
                ax.set_ylabel("")

            elif plot_name == "Churn by Demographics":
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                sns.set_palette(palettes[1])
                sns.countplot(x="gender", hue="Churn", data=df_processed, ax=axes[0, 0])
                axes[0, 0].set_title("Churn by Gender")
                sns.countplot(x="SeniorCitizen", hue="Churn", data=df_processed, ax=axes[0, 1])
                axes[0, 1].set_title("Churn by Senior Citizen")
                sns.set_palette(palettes[2])
                sns.countplot(x="Partner", hue="Churn", data=df_processed, ax=axes[1, 0])
                axes[1, 0].set_title("Churn by Partner")
                sns.countplot(x="Dependents", hue="Churn", data=df_processed, ax=axes[1, 1])
                axes[1, 1].set_title("Churn by Dependents")
            
            elif plot_name == "Churn by Services":
                services = ["PhoneService", "MultipleLines", "InternetService", 
                            "OnlineSecurity", "OnlineBackup", "DeviceProtection", 
                            "TechSupport", "StreamingTV", "StreamingMovies"]
                fig, axes = plt.subplots(5, 2, figsize=(14, 22))
                axes = axes.flatten() # Flatten to easily iterate
                for i, service in enumerate(services):
                    sns.set_palette(palettes[i % len(palettes)])
                    sns.countplot(x=service, hue="Churn", data=df_processed, ax=axes[i])
                    axes[i].set_title(f"Churn by {service}")
                    axes[i].tick_params(axis="x", rotation=30)
                # Hide any unused subplots if services < 10
                for j in range(len(services), len(axes)):
                    fig.delaxes(axes[j])
            
            elif plot_name == "Churn by Contract & Payment":
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                sns.set_palette(palettes[3])
                sns.countplot(x="Contract", hue="Churn", data=df_processed, order=["Month-to-month", "One year", "Two year"], ax=axes[0])
                axes[0].set_title("Churn by Contract")
                sns.set_palette(palettes[4])
                sns.countplot(x="PaymentMethod", hue="Churn", data=df_processed, ax=axes[1])
                axes[1].set_title("Churn by Payment Method")
                axes[1].tick_params(axis="x", rotation=30)

            elif plot_name == "Churn by Tenure Group":
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.set_palette(palettes[5])
                sns.countplot(x="TenureGroup", hue="Churn", data=df_processed, ax=ax)
                ax.set_title("Churn by Tenure Group")

            elif plot_name == "Tenure Distribution by Churn":
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.set_palette(palettes[0])
                sns.histplot(data=df_processed, x="tenure", hue="Churn", element="step", stat="density", common_norm=False, bins=24, ax=ax)
                ax.set_title("Tenure Distribution by Churn")

            elif plot_name == "Churn by Monthly Charges Group":
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.set_palette(palettes[1])
                sns.countplot(x="MonthlyChargesGroup", hue="Churn", data=df_processed, ax=ax)
                ax.set_title("Churn by Monthly Charges Group")

            elif plot_name == "Monthly Charges by Churn (Boxplot)":
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.set_palette(palettes[2])
                sns.boxplot(x="Churn", y="MonthlyCharges", data=df_processed, ax=ax)
                ax.set_title("Monthly Charges by Churn")
                ax.set_xticklabels(["No Churn", "Churn"]) # Map 0/1 back to labels

            elif plot_name == "Churn by Total Charges Group":
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.set_palette(palettes[3])
                sns.countplot(x="TotalChargesGroup", hue="Churn", data=df_processed, ax=ax)
                ax.set_title("Churn by Total Charges Group")
                ax.tick_params(axis="x", rotation=30)

            elif plot_name == "Correlation Heatmap":
                fig, ax = plt.subplots(figsize=(10, 8))
                # Select only numeric columns for correlation, including encoded Churn
                numeric_cols = df_processed.select_dtypes(include=np.number).columns
                corr = df_processed[numeric_cols].corr()
                sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0, ax=ax)
                ax.set_title("Correlation Heatmap of Numerical Features")

            elif plot_name == "Pairplot of Numerical Features":
                # Pairplot can be slow and resource-intensive for GUIs
                # Consider a simplified version or a warning
                if messagebox.askyesno("Confirmation", "Pairplot can take some time to render. Proceed?"):
                    selected_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Churn"] # Churn is already 0/1
                    pair_fig = sns.pairplot(df_processed[selected_cols], hue="Churn", 
                                            diag_kind="kde", plot_kws={"alpha": 0.6}, palette=palettes[4])
                    pair_fig.fig.suptitle("Pairplot of Numerical Features", y=1.02)
                    # This returns a PairGrid object, not a Figure directly. We need to embed its figure.
                    fig = pair_fig.fig 
                else:
                    ttk.Label(self.plot_display_frame, text="Pairplot cancelled by user.").pack()
                    return

            # Churn Rate plots (12-15 from visualizationdata.py)
            churn_rate_plots = {
                "Churn Rate by Internet Service": "InternetService",
                "Churn Rate by Contract": "Contract",
                "Churn Rate by Payment Method": "PaymentMethod",
                "Churn Rate by Tenure Group": "TenureGroup"
            }
            if plot_name in churn_rate_plots:
                group_col = churn_rate_plots[plot_name]
                fig, ax = plt.subplots(figsize=(10, 6))
                group_data = df_processed.groupby([group_col, "Churn"]).size().unstack(fill_value=0)
                group_data["Total"] = group_data.sum(axis=1)
                group_data["ChurnRate"] = group_data[1] / group_data["Total"] * 100 # Churn is 1
                
                current_palette = palettes[np.random.randint(0, len(palettes))]
                
                if group_col != "TenureGroup":
                    group_data["ChurnRate"].sort_values(ascending=False).plot(kind="bar", ax=ax, color=current_palette[1])
                    for p in ax.patches:
                        ax.annotate(f"{p.get_height():.1f}%", 
                                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                                    ha="center", va="center", xytext=(0, 10), textcoords="offset points")
                else: # Line plot for TenureGroup
                    group_data["ChurnRate"].plot(kind="line", marker="o", ax=ax, color=current_palette[1])
                    for x_val, y_val in zip(group_data.index, group_data["ChurnRate"]):
                         ax.text(x_val, y_val, f"{y_val:.1f}%", ha="center", va="bottom")
                
                ax.set_title(f"Churn Rate by {group_col.replace('Group', ' Group')}")
                ax.set_xlabel(group_col)
                ax.set_ylabel("Churn Rate (%)")
                if group_col == "PaymentMethod": ax.tick_params(axis="x", rotation=30)

            if fig:
                plt.tight_layout()
                canvas = FigureCanvasTkAgg(fig, master=self.plot_display_frame)
                canvas_widget = canvas.get_tk_widget()
                canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
                canvas.draw()
                plt.close(fig) # IMPORTANT: Close the figure to free memory
            elif plot_name not in ["Pairplot of Numerical Features"]: # If fig is None and not pairplot (which handles its own message)
                 ttk.Label(self.plot_display_frame, text=f"Plot \"{plot_name}\" not implemented yet or failed.").pack()

        except Exception as e:
            plt.close("all") # Close any open figures in case of error
            messagebox.showerror("Plotting Error", f"Could not display plot \"{plot_name}\":\n{e}")
            ttk.Label(self.plot_display_frame, text=f"Error generating plot: {plot_name}").pack()

    def setup_predict_tab(self):
        main_predict_frame = ttk.Frame(self.tab_predict)
        main_predict_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Model Selection
        model_frame = ttk.LabelFrame(main_predict_frame, text="1. Select Model")
        model_frame.pack(fill=tk.X, pady=5)
        self.selected_model_var = tk.StringVar()
        model_options = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "SVC"] # Add Neural Network later
        model_dropdown = ttk.Combobox(model_frame, textvariable=self.selected_model_var, values=model_options, state="readonly", width=30)
        model_dropdown.pack(pady=5, padx=10)
        model_dropdown.set(model_options[0]) # Default selection

        # Input Features
        input_frame = ttk.LabelFrame(main_predict_frame, text="2. Enter Customer Details")
        input_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Create a canvas and a scrollbar for the input fields
        canvas = tk.Canvas(input_frame)
        scrollbar = ttk.Scrollbar(input_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.input_fields = {}
        # Feature definitions (name, type, options/default for combobox or entry)
        # These should match columns in df_model_ready after preprocessing for prediction
        features = [
            ("gender", "combo", ["Male", "Female"]),
            ("SeniorCitizen", "combo", ["No", "Yes"]),
            ("Partner", "combo", ["No", "Yes"]),
            ("Dependents", "combo", ["No", "Yes"]),
            ("tenure", "entry", "e.g., 12"), # Numeric
            ("PhoneService", "combo", ["No", "Yes"]),
            ("MultipleLines", "combo", ["No phone service", "No", "Yes"]),
            ("InternetService", "combo", ["DSL", "Fiber optic", "No"]),
            ("OnlineSecurity", "combo", ["No internet service", "No", "Yes"]),
            ("OnlineBackup", "combo", ["No internet service", "No", "Yes"]),
            ("DeviceProtection", "combo", ["No internet service", "No", "Yes"]),
            ("TechSupport", "combo", ["No internet service", "No", "Yes"]),
            ("StreamingTV", "combo", ["No internet service", "No", "Yes"]),
            ("StreamingMovies", "combo", ["No internet service", "No", "Yes"]),
            ("Contract", "combo", ["Month-to-month", "One year", "Two year"]),
            ("PaperlessBilling", "combo", ["No", "Yes"]),
            ("PaymentMethod", "combo", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]),
            ("MonthlyCharges", "entry", "e.g., 70.5"), # Numeric
            ("TotalCharges", "entry", "e.g., 1500.0") # Numeric
        ]

        for i, (feature_name, widget_type, options) in enumerate(features):
            row_frame = ttk.Frame(scrollable_frame)
            row_frame.pack(fill=tk.X, pady=2)
            label = ttk.Label(row_frame, text=f"{feature_name.replace('_', ' ').title()}:", width=20, anchor="w")
            label.pack(side=tk.LEFT, padx=5)
            if widget_type == "combo":
                var = tk.StringVar()
                combo = ttk.Combobox(row_frame, textvariable=var, values=options, state="readonly", width=30)
                combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
                combo.set(options[0])
                self.input_fields[feature_name] = var
            elif widget_type == "entry":
                var = tk.StringVar()
                entry = ttk.Entry(row_frame, textvariable=var, width=33) # Increased width slightly
                entry.insert(0, options) # Placeholder text
                entry.bind("<FocusIn>", lambda e, v=var, p=options: v.set("") if v.get() == p else None)
                entry.bind("<FocusOut>", lambda e, v=var, p=options: v.set(p) if v.get() == "" else None)
                entry.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
                self.input_fields[feature_name] = var
        
        # Prediction Button and Result Display
        action_frame = ttk.Frame(main_predict_frame) # Place it in main_predict_frame, not scrollable
        action_frame.pack(fill=tk.X, pady=10)
        predict_button = ttk.Button(action_frame, text="Predict Churn", command=self.perform_prediction, width=20)
        predict_button.pack(side=tk.LEFT, padx=10)
        self.prediction_result_var = tk.StringVar(value="Prediction: -")
        result_label = ttk.Label(action_frame, textvariable=self.prediction_result_var, font=("Helvetica", 12, "bold"))
        result_label.pack(side=tk.LEFT, padx=10)

    def perform_prediction(self):
        if df_model_ready is None:
            messagebox.showwarning("Data Not Loaded", "Please load data first using File > Load CSV Data.")
            return
        if not self.selected_model_var.get():
            messagebox.showwarning("Model Not Selected", "Please select a model.")
            return

        # Collect input data
        input_data = {}
        try:
            for feature, var in self.input_fields.items():
                value = var.get()
                # Basic validation for numeric fields
             
        except ValueError as ve:
            messagebox.showerror("Input Error", str(ve))
            return
        
        # Create a DataFrame from input
        input_df = pd.DataFrame([input_data])

        # TODO: Preprocess input_df to match the format expected by the selected model
        # This is a CRITICAL step and needs to align with how models were trained in models.ipynb
        # (e.g., one-hot encoding, scaling, tenure grouping if used by model)
        # For now, this is a placeholder
        messagebox.showinfo("Prediction (Placeholder)", f"Model: {self.selected_model_var.get()}\nInput: {input_data}\n\nPrediction logic and full preprocessing for input data are not yet implemented.")
        self.prediction_result_var.set("Prediction: (Not Implemented)")

    def setup_performance_tab(self):
        label = ttk.Label(self.tab_performance, text="Model performance metrics will be displayed here after models are trained/loaded.")
        label.pack(pady=20, padx=10)
        # Placeholder for performance display (e.g., a Text widget or Treeview)
        self.performance_text = tk.Text(self.tab_performance, wrap=tk.WORD, height=20, width=80)
        self.performance_text.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        self.performance_text.insert(tk.END, "Model training and evaluation are not yet implemented in the GUI.\nThis section will show metrics like accuracy, confusion matrices, etc., for each model.")
        self.performance_text.config(state=tk.DISABLED)

if __name__ == "__main__":
    app = ChurnApp()
    # Attempt to auto-load data if available (for development convenience)
    # Comment out or remove for final distribution
    # try:
    #     if load_and_preprocess_data("WA_Fn-UseC_-Telco-Customer-Churn.csv"): # Assumes file is in same dir
    #         app.refresh_visuals_tab()
    # except FileNotFoundError:
    #     print("Development: WA_Fn-UseC_-Telco-Customer-Churn.csv not found for auto-load.")
        
    app.mainloop()

