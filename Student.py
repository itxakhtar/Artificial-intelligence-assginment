import json

class Person:
    def __init__(self, name):
        self._name = name


class Student(Person):
    school_name = "IUB"

    def __init__(self, sid, name, age):
        super().__init__(name)
        self.sid = sid
        self.__age = age

    def display(self):
        print(f"ID: {self.sid}, Name: {self._name}, Age: {self.__age}, School: {Student.school_name}")

    def get_age(self):
        return self.__age

    def set_age(self, age):
        if 5 <= age <= 100:
            self.__age = age

    @classmethod
    def change_school(cls, new_name):
        cls.school_name = new_name


class StudentSystem:
    def __init__(self):
        self.students = []
        self.load_data()

    def add_student(self):
        try:
            sid = input("Enter ID: ").strip()
            if not sid:
                print("ID cannot be empty!")
                return

            for s in self.students:
                if s.sid == sid:
                    print("ID already exists!")
                    return

            name = input("Enter Name: ").strip()
            if not name:
                print(" Name cannot be empty!")
                return

            age = int(input("Enter Age: "))
            if age < 5 or age > 100:
                print(" Age must be between 5 and 100!")
                return

            self.students.append(Student(sid, name, age))
            print("✅ Student added!")

        except ValueError:
            print("Invalid input!")

    def view_students(self):
        if not self.students:
            print("⚠ No records found!")
            return

        print("\n--- Students ---")
        for s in self.students:
            s.display()

    def search_student(self):
        sid = input("Enter ID: ").strip()
        for s in self.students:
            if s.sid == sid:
                s.display()
                return
        print(" Not found!")

    def update_student(self):
        sid = input("Enter ID: ").strip()
        for s in self.students:
            if s.sid == sid:
                new_name = input("New Name: ").strip()
                if new_name:
                    s._name = new_name

                try:
                    new_age = int(input("New Age: "))
                    s.set_age(new_age)
                except:
                    print("Invalid age!")

                print("✅ Updated!")
                return
        print(" Not found!")

    def delete_student(self):
        sid = input("Enter ID: ").strip()
        for s in self.students:
            if s.sid == sid:
                self.students.remove(s)
                print("✅ Deleted!")
                return
        print(" Not found!")

    def save_data(self):
        try:
            data = [{"id": s.sid, "name": s._name, "age": s.get_age()} for s in self.students]
            with open("students.json", "w") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print("Save error:", e)

    def load_data(self):
        try:
            with open("students.json", "r") as f:
                data = json.load(f)
                for d in data:
                    self.students.append(Student(d["id"], d["name"], d["age"]))
        except:
            pass


def main():
    system = StudentSystem()

    while True:
        print("\n===== STUDENT MANAGEMENT SYSTEM =====")
        print("1. Add Student")
        print("2. View Students")
        print("3. Search Student")
        print("4. Update Student")
        print("5. Delete Student")
        print("6. Change School Name")
        print("7. Exit")

        # ✅ FIXED INPUT DISPLAY
        print("Enter choice: ", end="", flush=True)
        choice = input().strip()

        if choice == "1":
            system.add_student()
        elif choice == "2":
            system.view_students()
        elif choice == "3":
            system.search_student()
        elif choice == "4":
            system.update_student()
        elif choice == "5":
            system.delete_student()
        elif choice == "6":
            new_name = input("New school name: ").strip()
            if new_name:
                Student.change_school(new_name)
                print("✅ School updated!")
        elif choice == "7":
            system.save_data()
            print("💾 Saved. Exit.")
            break
        else:
            print("❌ Invalid choice!")


if __name__ == "__main__":
    main()