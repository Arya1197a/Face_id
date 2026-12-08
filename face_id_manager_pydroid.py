# Face ID Manager - Android/Pydroid 3 prototype
# Privacy-first demo: enroll only people who have given informed consent.
# This is NOT suitable for security, attendance enforcement, or identity verification.

import os
import sqlite3
import time
from datetime import datetime

import cv2
import numpy as np

from kivy.app import App
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.checkbox import CheckBox
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.textinput import TextInput
from kivy.utils import platform

APP_DIR = os.path.join(os.path.expanduser("~"), "FaceIDManager")
os.makedirs(APP_DIR, exist_ok=True)
DB_PATH = os.path.join(APP_DIR, "face_manager.db")

# OpenCV's bundled Haar cascade is used only to locate a face.
CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)


def database():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            age TEXT,
            notes TEXT,
            template BLOB NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER,
            display_name TEXT NOT NULL,
            event_time TEXT NOT NULL,
            confidence_note TEXT NOT NULL
        )
    """)
    con.commit()
    return con


def face_template(frame):
    """Return a simple normalized grayscale face template, or None."""
    if frame is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(70, 70)
    )
    if len(faces) == 0:
        return None
    # Use the largest detected face.
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    face = gray[y:y+h, x:x+w]
    face = cv2.resize(face, (64, 64), interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    return face


def frame_distance(a, b):
    """A basic pixel-distance demo, not a robust biometric matcher."""
    aa = np.frombuffer(a, dtype=np.uint8).reshape((64, 64))
    bb = np.frombuffer(b, dtype=np.uint8).reshape((64, 64))
    return float(np.mean(cv2.absdiff(aa, bb)))


class FaceManagerApp(App):
    def build(self):
        self.title = "Face ID Manager"
        self.camera_on = False
        self.mode = "idle"
        self.last_match_log = 0
        self.pending_template = None
        self.latest_frame = None

        root = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))
        root.add_widget(Label(
            text="[b]FACE ID MANAGER[/b]\\n[ size=12 ]Local demo • Consent required[/size]",
            markup=True, size_hint_y=None, height=dp(58), color=(0.12, 0.35, 0.75, 1)
        ))

        self.preview = Image(allow_stretch=True, keep_ratio=True, size_hint_y=0.52)
        root.add_widget(self.preview)

        self.status = Label(
            text="Camera is off. Start the camera to enroll or recognize.",
            size_hint_y=None, height=dp(48), halign="center", valign="middle"
        )
        self.status.bind(size=lambda *_: setattr(self.status, "text_size", self.status.size))
        root.add_widget(self.status)

        row1 = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        self.camera_btn = Button(text="Start camera")
        self.camera_btn.bind(on_press=self.toggle_camera)
        row1.add_widget(self.camera_btn)
        enroll_btn = Button(text="Enroll person")
        enroll_btn.bind(on_press=self.open_enroll)
        row1.add_widget(enroll_btn)
        root.add_widget(row1)

        row2 = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        recognize_btn = Button(text="Start recognition")
        recognize_btn.bind(on_press=self.start_recognition)
        row2.add_widget(recognize_btn)
        stop_btn = Button(text="Stop recognition")
        stop_btn.bind(on_press=self.stop_recognition)
        row2.add_widget(stop_btn)
        root.add_widget(row2)

        row3 = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(6))
        people_btn = Button(text="People")
        people_btn.bind(on_press=self.show_people)
        row3.add_widget(people_btn)
        history_btn = Button(text="History")
        history_btn.bind(on_press=self.show_history)
        row3.add_widget(history_btn)
        root.add_widget(row3)

        note = Label(
            text="Privacy: data stays in this app's local database. Delete profiles when no longer needed.",
            font_size="11sp", size_hint_y=None, height=dp(38),
            halign="center", valign="middle"
        )
        note.bind(size=lambda *_: setattr(note, "text_size", note.size))
        root.add_widget(note)

        self.db = database()
        if platform == "android":
            try:
                from android.permissions import request_permissions, Permission
                request_permissions([Permission.CAMERA])
            except Exception:
                pass
        Clock.schedule_interval(self.update_camera, 1 / 12)
        return root

    def toggle_camera(self, *_):
        if self.camera_on:
            self.camera_on = False
            self.camera_btn.text = "Start camera"
            self.status.text = "Camera stopped."
            return
        self.camera_on = True
        self.camera_btn.text = "Stop camera"
        self.status.text = "Opening camera… If Android asks, allow camera access."

    def update_camera(self, _dt):
        if not self.camera_on:
            return
        # Kivy Camera uses Android's camera backend in Pydroid/Kivy environments.
        if not hasattr(self, "_camera_widget"):
            try:
                from kivy.uix.camera import Camera
                self._camera_widget = Camera(play=True, resolution=(640, 480))
                self._camera_widget.opacity = 0
                # Keep the camera widget in the widget tree so its provider runs.
                self.root.add_widget(self._camera_widget)
            except Exception as e:
                self.status.text = "Camera setup error: " + str(e)[:100]
                self.camera_on = False
                self.camera_btn.text = "Start camera"
                return

        tex = self._camera_widget.texture
        if tex is None:
            self.status.text = "Waiting for camera… Check Android camera permission."
            return
        try:
            w, h = tex.size
            rgba = np.frombuffer(tex.pixels, dtype=np.uint8).reshape((h, w, 4))
            frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
            self.latest_frame = frame.copy()

            # Show preview with detected face rectangle.
            display = frame.copy()
            gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(gray, 1.15, 5, minSize=(70, 70))
            for (x, y, fw, fh) in faces:
                cv2.rectangle(display, (x, y), (x+fw, y+fh), (40, 190, 90), 2)
            display = cv2.cvtColor(cv2.flip(display, 0), cv2.COLOR_BGR2RGB)
            out = Texture.create(size=(display.shape[1], display.shape[0]), colorfmt="rgb")
            out.blit_buffer(display.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
            self.preview.texture = out

            if self.mode == "recognize":
                self.recognize_frame(frame)
        except Exception as e:
            self.status.text = "Camera frame error: " + str(e)[:100]

    def open_enroll(self, *_):
        if not self.camera_on or self.latest_frame is None:
            self.message("Start the camera first, then position one consenting person in view.")
            return

        box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(6))
        first = TextInput(hint_text="First name", multiline=False)
        last = TextInput(hint_text="Last name", multiline=False)
        age = TextInput(hint_text="Age (optional)", multiline=False, input_filter="int")
        notes = TextInput(hint_text="Notes (optional)", multiline=False)
        consent_row = BoxLayout(size_hint_y=None, height=dp(42))
        consent = CheckBox(size_hint_x=None, width=dp(48))
        consent_row.add_widget(consent)
        consent_row.add_widget(Label(text="The person agrees to face-template storage."))
        box.add_widget(first); box.add_widget(last); box.add_widget(age)
        box.add_widget(notes); box.add_widget(consent_row)
        actions = BoxLayout(size_hint_y=None, height=dp(46), spacing=dp(6))
        save = Button(text="Capture & save")
        cancel = Button(text="Cancel")
        actions.add_widget(save); actions.add_widget(cancel)
        box.add_widget(actions)
        pop = Popup(title="Enroll with consent", content=box, size_hint=(0.94, 0.78))

        def do_save(*_):
            if not consent.active:
                self.message("Consent is required. No profile was saved.")
                return
            if not first.text.strip() or not last.text.strip():
                self.message("Enter first and last name.")
                return
            template = face_template(self.latest_frame)
            if template is None:
                self.message("No clear face detected. Improve lighting and try again.")
                return
            self.db.execute(
                "INSERT INTO people(first_name,last_name,age,notes,template,created_at) VALUES(?,?,?,?,?,?)",
                (first.text.strip(), last.text.strip(), age.text.strip(), notes.text.strip(),
                 template.tobytes(), datetime.now().isoformat(timespec="seconds"))
            )
            self.db.commit()
            pop.dismiss()
            self.status.text = "Profile saved locally for " + first.text.strip() + " " + last.text.strip()

        save.bind(on_press=do_save)
        cancel.bind(on_press=pop.dismiss)
        pop.open()

    def start_recognition(self, *_):
        if not self.camera_on:
            self.message("Start the camera first.")
            return
        count = self.db.execute("SELECT COUNT(*) FROM people").fetchone()[0]
        if count == 0:
            self.message("No enrolled profiles yet. Add a consenting person first.")
            return
        self.mode = "recognize"
        self.status.text = "Recognition is active for enrolled profiles only."

    def stop_recognition(self, *_):
        self.mode = "idle"
        self.status.text = "Recognition stopped."

    def recognize_frame(self, frame):
        template = face_template(frame)
        if template is None:
            self.status.text = "Looking for a face…"
            return
        rows = self.db.execute(
            "SELECT id, first_name, last_name, template FROM people"
        ).fetchall()
        if not rows:
            self.status.text = "No enrolled profiles."
            return
        best = None
        for pid, first, last, blob in rows:
            dist = frame_distance(template.tobytes(), blob)
            if best is None or dist < best[0]:
                best = (dist, pid, first, last)
        # This deliberately conservative demo threshold is not a calibrated score.
        if best and best[0] < 38:
            name = best[2] + " " + best[3]
            self.status.text = "Possible match: " + name + " (demo match)"
            now = time.time()
            if now - self.last_match_log > 10:
                self.db.execute(
                    "INSERT INTO history(person_id,display_name,event_time,confidence_note) VALUES(?,?,?,?)",
                    (best[1], name, datetime.now().isoformat(timespec="seconds"),
                     "Possible match; not verified")
                )
                self.db.commit()
                self.last_match_log = now
        else:
            self.status.text = "Face detected, but no likely enrolled match."

    def show_people(self, *_):
        rows = self.db.execute(
            "SELECT id, first_name, last_name, age, created_at FROM people ORDER BY id DESC"
        ).fetchall()
        box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(6))
        if not rows:
            box.add_widget(Label(text="No profiles saved."))
        for pid, first, last, age, created in rows:
            row = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(5))
            row.add_widget(Label(text=f"{first} {last}  •  {age or 'Age not set'}"))
            delete = Button(text="Delete", size_hint_x=None, width=dp(85))
            delete.bind(on_press=lambda _b, p=pid: self.delete_person(p))
            row.add_widget(delete)
            box.add_widget(row)
        close = Button(text="Close", size_hint_y=None, height=dp(44))
        box.add_widget(close)
        pop = Popup(title="Saved people", content=box, size_hint=(0.95, 0.8))
        close.bind(on_press=pop.dismiss)
        pop.open()

    def delete_person(self, pid):
        self.db.execute("DELETE FROM people WHERE id=?", (pid,))
        self.db.execute("DELETE FROM history WHERE person_id=?", (pid,))
        self.db.commit()
        self.message("Profile and its history entries deleted. Reopen People to refresh.")

    def show_history(self, *_):
        rows = self.db.execute(
            "SELECT display_name,event_time,confidence_note FROM history ORDER BY id DESC LIMIT 100"
        ).fetchall()
        text = "\n".join([f"{n}\n{t} — {note}" for n, t, note in rows]) or "No history yet."
        box = BoxLayout(orientation="vertical", padding=dp(10), spacing=dp(8))
        view = TextInput(text=text, readonly=True)
        clear = Button(text="Clear history", size_hint_y=None, height=dp(46))
        close = Button(text="Close", size_hint_y=None, height=dp(46))
        box.add_widget(view); box.add_widget(clear); box.add_widget(close)
        pop = Popup(title="Recognition history", content=box, size_hint=(0.95, 0.8))
        def clear_history(*_):
            self.db.execute("DELETE FROM history")
            self.db.commit()
            view.text = "No history yet."
        clear.bind(on_press=clear_history)
        close.bind(on_press=pop.dismiss)
        pop.open()

    def message(self, msg):
        Popup(title="Face ID Manager", content=Label(text=msg),
              size_hint=(0.88, 0.34)).open()

    def on_stop(self):
        self.camera_on = False
        self.mode = "idle"
        try:
            if hasattr(self, "_camera_widget"):
                self._camera_widget.play = False
            self.db.close()
        except Exception:
            pass


if __name__ == "__main__":
    FaceManagerApp().run()
