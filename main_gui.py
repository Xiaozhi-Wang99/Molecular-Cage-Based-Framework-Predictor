import sys
import os
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QGridLayout, QLabel, QLineEdit,
                             QPushButton, QComboBox, QMessageBox, QFrame)
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon
from PyQt5.QtCore import Qt
from rdkit import Chem
from rdkit.Chem import Draw
from utils_gui import calc_ecfp, csv_to_dict, gui_predict_single
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
from joblib import load
import ctypes
from pathlib import Path

class PCCGCN_GUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.default_L_A = "O=C(C1=CC(C(O)=O)=CC(NCC2=CC=CC=C2)=C1)O"
        self.default_L_B = "O=C(C1=CC(C(O)=O)=CC(NCC2=CC=CC=C2)=C1)O"
        self.default_v = "OC1=C(S(C2=CC(C(C)(C)C)=CC(S(C3=C(O)C(S(=O)4=O)=CC(C(C)(C)C)=C3)(=O)=O)=C2O)(=O)=O)C=C(C(C)(C)C)C=C1S(C5=CC(C(C)(C)C)=CC4=C5O)(=O)=O"
        self.metals = ["Co", "Zn", "Ni", "Fe", "Mn", "Mg", "Cr", "Zr", "Ce", "Cu", "K", "Ag"]
        self.logo_path = str(Path(__file__).resolve().parent / "Figure" / "LOGO.jpg")
        self.initUI()
        self.clear_inputs()
        self.similarity_threshold = 0.3

    def initUI(self):
        self.setWindowTitle('Molecular-Cage-Based Framework Predictor')
        self.resize(1000, 600)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)

        header_layout = QHBoxLayout()

        if os.path.exists("Figure/LOGO.jpg"):
            self.setWindowIcon(QIcon("Figure/LOGO.jpg"))

        self.logo_label = QLabel()
        self.logo_label.setFixedSize(80, 80)
        if os.path.exists(self.logo_path):
            pixmap = QPixmap(self.logo_path).scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.logo_label.setPixmap(pixmap)
        else:
            self.logo_label.setText("[ LOGO ]")
            self.logo_label.setStyleSheet("border: 1px solid gray;")
            self.logo_label.setAlignment(Qt.AlignCenter)

        title_label = QLabel("Molecular-Cage-Based Framework Predictor")
        title_label.setFont(QFont("Arial", 22, QFont.Bold))

        right_spacer = QWidget()
        right_spacer.setFixedSize(80, 80)

        offset = 35  # LOGO distance

        header_layout.addSpacing(offset)
        header_layout.addWidget(self.logo_label)
        header_layout.addStretch()
        header_layout.addWidget(title_label, alignment=Qt.AlignCenter)
        header_layout.addStretch()
        header_layout.addWidget(right_spacer)
        # header_layout.addSpacing(offset)

        main_layout.addLayout(header_layout)
        main_layout.addSpacing(20) # distance between header and ligand

        grid_layout = QGridLayout()
        grid_layout.setHorizontalSpacing(15)

        input_h_layout = QHBoxLayout()
        header_font = QFont("Arial", 16, QFont.Bold)
        vbox_a = QVBoxLayout()
        lbl_a = QLabel("Ligand A")
        lbl_a.setFont(header_font)
        vbox_a.addWidget(lbl_a, alignment=Qt.AlignCenter)
        self.input_L_A = QLineEdit()
        self.input_L_A.setStyleSheet("font-family: Arial; font-size: 13px; padding: 2px;")
        self.input_L_A.setFixedWidth(200)
        self.input_L_A.textEdited.connect(self.on_ligand_a_edited)
        self.input_L_A.editingFinished.connect(self.refresh_ligand_images)
        vbox_a.addWidget(self.input_L_A, alignment=Qt.AlignCenter)
        self.img_L_A = self.create_image_label(200, 200)
        vbox_a.addWidget(self.img_L_A, alignment=Qt.AlignCenter)

        vbox_b = QVBoxLayout()
        lbl_b = QLabel("Ligand B")
        lbl_b.setFont(header_font)
        vbox_b.addWidget(lbl_b, alignment=Qt.AlignCenter)
        self.input_L_B = QLineEdit()
        self.input_L_B.setStyleSheet("font-family: Arial; font-size: 13px; padding: 2px;")
        self.input_L_B.setFixedWidth(200)
        self.input_L_B.textEdited.connect(self.on_ligand_b_edited)
        self.input_L_B.editingFinished.connect(lambda: self.update_image(self.input_L_B, self.img_L_B))
        vbox_b.addWidget(self.input_L_B, alignment=Qt.AlignCenter)
        self.img_L_B = self.create_image_label(200, 200)
        vbox_b.addWidget(self.img_L_B, alignment=Qt.AlignCenter)

        vbox_v = QVBoxLayout()
        lbl_v = QLabel("Ligand V")
        lbl_v.setFont(header_font)
        vbox_v.addWidget(lbl_v, alignment=Qt.AlignCenter)
        self.input_v = QLineEdit()
        self.input_v.setStyleSheet("font-family: Arial; font-size: 13px; padding: 2px;")
        self.input_v.setFixedWidth(280)
        self.input_v.textEdited.connect(self.reset_result_ui)
        self.input_v.editingFinished.connect(lambda: self.update_image(self.input_v, self.img_v))
        vbox_v.addWidget(self.input_v, alignment=Qt.AlignCenter)
        self.img_v = self.create_image_label(280, 200)
        vbox_v.addWidget(self.img_v, alignment=Qt.AlignCenter)

        vbox_m = QVBoxLayout()
        lbl_m = QLabel("Metal")
        lbl_m.setFont(header_font)
        vbox_m.addWidget(lbl_m, alignment=Qt.AlignCenter)
        self.combo_m = QComboBox()
        self.combo_m.addItems(self.metals)
        self.combo_m.setFixedWidth(140)
        self.combo_m.setStyleSheet("font-family: Arial; font-size: 18px; padding: 2px;")
        self.combo_m.activated[str].connect(self.update_metal_display)
        vbox_m.addWidget(self.combo_m, alignment=Qt.AlignCenter)
        self.img_m = QLabel()
        self.img_m.setFixedSize(140, 200)
        self.img_m.setAlignment(Qt.AlignCenter)
        self.img_m.setFont(QFont("Arial", 36, QFont.Bold))
        self.img_m.setStyleSheet("background-color: white; border: 1px solid #ccc; border-radius: 10px; color: #333;")
        vbox_m.addWidget(self.img_m, alignment=Qt.AlignCenter)

        input_h_layout.addStretch(1)  # Stretch
        input_h_layout.addLayout(vbox_a)
        input_h_layout.addStretch(1)
        input_h_layout.addLayout(vbox_b)
        input_h_layout.addStretch(1)
        input_h_layout.addLayout(vbox_v)
        input_h_layout.addStretch(1)
        input_h_layout.addLayout(vbox_m)
        input_h_layout.addStretch(1)

        main_layout.addLayout(input_h_layout)
        main_layout.addSpacing(35)  # distance between ligand and run analysis

        font = QFont("Arial", 16, QFont.Bold)
        btn_layout = QHBoxLayout()
        self.btn_predict = QPushButton("Run Analysis")
        self.btn_predict.setFixedSize(200, 45)
        self.btn_predict.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; font-size: 20px; border-radius: 5px;")
        self.btn_predict.setFont(font)
        self.btn_predict.clicked.connect(self.run_prediction)

        self.btn_clear = QPushButton("Clear All")
        self.btn_clear.setFixedSize(200, 45)
        self.btn_clear.setStyleSheet(
            "background-color: #FFFFFF; color: #333333; font-weight: bold; font-size: 20px; border: 2px solid #ccc; border-radius: 5px;")
        self.btn_clear.setFont(font)
        self.btn_clear.clicked.connect(self.clear_inputs)

        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_predict)
        btn_layout.addSpacing(30)
        btn_layout.addWidget(self.btn_clear)
        btn_layout.addStretch()

        main_layout.addLayout(btn_layout)
        main_layout.addSpacing(40)  # distance between run analysis and result

        result_layout = QHBoxLayout()
        self.container_cage, self.lbl_cage_res = self.create_result_card("Cage")
        self.container_frame, self.lbl_frame_res = self.create_result_card("Framework")

        result_layout.addStretch()
        result_layout.addWidget(self.container_cage)
        result_layout.addSpacing(60) # distance between Cage and Framework
        result_layout.addWidget(self.container_frame)
        result_layout.addStretch()

        main_layout.addLayout(result_layout)

        self.lbl_conclusion = QLabel("")
        self.lbl_conclusion.setFont(QFont("Arial", 16, QFont.Bold))
        self.lbl_conclusion.setAlignment(Qt.AlignCenter)
        self.lbl_conclusion.setStyleSheet("color: black; margin-top: 15px;")
        main_layout.addWidget(self.lbl_conclusion)
        main_layout.addStretch()

    def create_image_label(self, w, h):
        lbl = QLabel()
        lbl.setFixedSize(w, h)
        lbl.setStyleSheet("background-color: white; border: 1px solid #ccc;")
        lbl.setAlignment(Qt.AlignCenter)
        return lbl

    def create_result_card(self, title_text):
        container = QWidget()
        container.setFixedSize(220, 130)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        title = QLabel(title_text)
        title.setFixedHeight(40)
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Arial", 18, QFont.Bold))
        title.setStyleSheet(
            "background-color: #3b5998; color: white; border-top-left-radius: 8px; border-top-right-radius: 8px; border: 2px solid #3b5998;")

        res = QLabel("?")
        res.setFixedHeight(90)
        res.setAlignment(Qt.AlignCenter)
        res.setFont(QFont("Arial", 28, QFont.Bold))
        res.setStyleSheet(
            "background-color: #eaeaea; color: #555; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px; border: 2px solid #bbb; border-top: none;")

        layout.addWidget(title)
        layout.addWidget(res)

        return container, res

    def set_card_state(self, label, result_text, state):
        label.setText(result_text)
        if state == "grey":
            label.setStyleSheet(
                "background-color: #eaeaea; color: #555; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px; border: 2px solid #bbb; border-top: none;")
        elif state == "green":
            label.setStyleSheet(
                "background-color: #d4edda; color: #155724; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px; border: 2px solid #28a745; border-top: none;")
        elif state == "red":
            label.setStyleSheet(
                "background-color: #f8d7da; color: #721c24; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px; border: 2px solid #dc3545; border-top: none;")

    def reset_result_ui(self):
        self.set_card_state(self.lbl_cage_res, "?", "grey")
        self.set_card_state(self.lbl_frame_res, "?", "grey")
        self.lbl_conclusion.setText("")

    def update_metal_display(self, text):
        self.img_m.setText(text)
        self.reset_result_ui()

    def update_image(self, input_widget, label_widget):
        smiles = input_widget.text().strip()
        input_widget.setCursorPosition(0)  # Smiles left

        if not smiles:
            label_widget.clear()
            label_widget.setText("No SMILES")
            return False

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            label_widget.clear()
            label_widget.setText("Invalid SMILES")
            label_widget.setStyleSheet("background-color: #ffe6e6; border: 1px solid red; color: red;")
            return False

        label_widget.setStyleSheet("background-color: white; border: 1px solid #ccc; color: black;")
        w, h = label_widget.width(), label_widget.height()
        img = Draw.MolToImage(mol, size=(w, h))
        img = img.convert("RGBA")
        data = img.tobytes("raw", "RGBA")
        qim = QImage(data, img.size[0], img.size[1], QImage.Format_RGBA8888)
        label_widget.setPixmap(QPixmap.fromImage(qim))
        return True

    def on_ligand_a_edited(self, text):
        self.reset_result_ui()

        if self.follow_a:
            self.input_L_B.setText(text)

    def on_ligand_b_edited(self, text):
        self.reset_result_ui()

        self.follow_a = text == self.input_L_A.text()

    def refresh_ligand_images(self):
        self.update_image(self.input_L_A, self.img_L_A)

        if self.follow_a:
            self.update_image(self.input_L_B, self.img_L_B)

    def clear_inputs(self):
        self.follow_a = True
        self.input_L_A.setText(self.default_L_A)
        self.input_L_B.setText(self.default_L_B)
        self.input_v.setText(self.default_v)
        self.combo_m.setCurrentIndex(0)

        self.img_m.setText(self.combo_m.currentText())

        self.update_image(self.input_L_A, self.img_L_A)
        self.update_image(self.input_L_B, self.img_L_B)
        self.update_image(self.input_v, self.img_v)

        self.reset_result_ui()

    def has_double_cooh(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        cooh_pattern = Chem.MolFromSmarts("[#6][CX3](=O)[OX2H1]")  # [#6] random C
        matches = mol.GetSubstructMatches(cooh_pattern)
        return len(matches) == 2

    def check_is_ood(self, s_L_A, s_L_B, s_v, model_dir):
        ad_model_L_path = model_dir + 'Ligand_L_lof_model.joblib'
        ad_model_V_path = model_dir + 'Ligand_V_lof_model.joblib'

        if os.path.exists(ad_model_L_path) and os.path.exists(ad_model_V_path):
            ad_model_L = load(ad_model_L_path)
            ad_model_V = load(ad_model_V_path)

            mol_A = Chem.MolFromSmiles(s_L_A)
            mol_B = Chem.MolFromSmiles(s_L_B)
            mol_V = Chem.MolFromSmiles(s_v)

            fp_l1 = calc_ecfp([mol_A])
            fp_l2 = calc_ecfp([mol_B])
            fp_v = calc_ecfp([mol_V])

            if hasattr(fp_l1, 'numpy'):
                fp_l1 = fp_l1.numpy()
                fp_l2 = fp_l2.numpy()
                fp_v = fp_v.numpy()

            fp_l1 = (fp_l1 > 0).astype(bool)
            fp_l2 = (fp_l2 > 0).astype(bool)
            fp_v = (fp_v > 0).astype(bool)

            ood_la = ad_model_L.predict(fp_l1)[0] == -1
            ood_lb = ad_model_L.predict(fp_l2)[0] == -1
            ood_v = ad_model_V.predict(fp_v)[0] == -1

            if ood_la or ood_lb or ood_v:
                return True

        return False

    def run_prediction(self):
        s_L_A = self.input_L_A.text().strip()
        s_L_B = self.input_L_B.text().strip()
        s_v = self.input_v.text().strip()
        metal = self.combo_m.currentText()

        if not all([Chem.MolFromSmiles(s_L_A), Chem.MolFromSmiles(s_L_B), Chem.MolFromSmiles(s_v)]):
            QMessageBox.critical(self, "Input Error",
                                 "One or more SMILES strings are invalid. Please check chemical valency and syntax.")
            return

        self.lbl_conclusion.setText("Predicting... Please wait.")
        QApplication.processEvents()

        try:
            model_dir = './model/'
            elemental_path = './data/elemental_descriptors.csv'

            is_ood = self.check_is_ood(s_L_A, s_L_B, s_v, model_dir)
            if is_ood:
                QMessageBox.warning(self,
                                    "Out of Distribution Error",
                                    "\nThe combinations are out of the training distribution."
                                    "\nPrediction is cancelled.")
                self.lbl_conclusion.setText("")
                self.set_card_state(self.lbl_cage_res, "?", "grey")
                self.set_card_state(self.lbl_frame_res, "?", "grey")
                return

            la_has_double_cooh = self.has_double_cooh(s_L_A)
            lb_has_double_cooh = self.has_double_cooh(s_L_B)
            if not la_has_double_cooh or not lb_has_double_cooh:
                self.set_card_state(self.lbl_cage_res, "No", "red")
                self.set_card_state(self.lbl_frame_res, "No", "red")
                self.lbl_conclusion.setText("Neither cage nor framework formation is predicted.")
                return

            elemental_dict = csv_to_dict(elemental_path)
            result_cage, result_frame = gui_predict_single(
                s_L_A, s_L_B, s_v, metal, elemental_dict, model_dir, DEVICE
            )

            if result_cage == 0:
                self.set_card_state(self.lbl_cage_res, "No", "red")
                self.set_card_state(self.lbl_frame_res, "No", "red")
                self.lbl_conclusion.setText("Neither cage nor framework formation is predicted.")
            else:
                self.set_card_state(self.lbl_cage_res, "Yes", "green")
                if result_frame == 1:
                    self.set_card_state(self.lbl_frame_res, "Yes", "green")
                    self.lbl_conclusion.setText("Both cage and framework formation are predicted.")
                else:
                    self.set_card_state(self.lbl_frame_res, "No", "red")
                    self.lbl_conclusion.setText("Only cage formation is predicted.")

        except Exception as e:
            self.lbl_conclusion.setText("")
            QMessageBox.critical(self, "Prediction Error", f"An error occurred during prediction:\n{str(e)}")

def install_native_icons(window, icon):
    from ctypes import wintypes
    from PyQt5.QtWinExtras import QtWin

    user = ctypes.WinDLL("user32", use_last_error=True)
    send = user.SendMessageW
    send.argtypes = (wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t)
    send.restype = ctypes.c_ssize_t
    hwnd = int(window.winId())
    handles = []
    for kind, metric in ((0, 49), (1, 11)):
        size = user.GetSystemMetrics(metric)
        handle = (window.native_icons[kind] if hasattr(window, "native_icons")
                  else int(QtWin.toHICON(icon.pixmap(size, size))))
        if not handle:
            raise RuntimeError("Could not create Windows icon")
        handles.append(handle)
        send(hwnd, 0x0080, kind, handle)
        if send(hwnd, 0x007F, kind, 0) != handle:
            print("Windows icon verification failed:", kind)
    window.native_icons = handles


if __name__ == '__main__':
    if sys.platform == "win32":
        set_id = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        set_id.argtypes = [ctypes.c_wchar_p]
        set_id.restype = ctypes.c_long
        if set_id("PCCPredictor.Framework.Desktop") != 0:
            print("Unable to set Windows application ID")

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    app.setApplicationName("PCCPredictor")
    logo_path = Path(__file__).resolve().parent / "Figure" / "LOGO.jpg"
    logo = QPixmap(str(logo_path))
    if logo.isNull():
        raise RuntimeError(f"Cannot load {logo_path}")
    icon = QIcon()
    for size in (16, 20, 24, 32, 40, 48, 64, 96, 128, 256):
        icon.addPixmap(logo.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    app.setWindowIcon(icon)
    gui = PCCGCN_GUI()
    gui.setWindowIcon(icon)
    if sys.platform == "win32":
        install_native_icons(gui, icon)
    gui.show()
    if sys.platform == "win32":
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(250, lambda: install_native_icons(gui, icon))
    sys.exit(app.exec_())
