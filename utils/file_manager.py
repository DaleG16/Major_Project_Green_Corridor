import os
import tempfile


class FileManager:

    @staticmethod
    def save_uploaded_file(uploaded_file):

        suffix = os.path.splitext(uploaded_file.name)[1]

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        )

        temp_file.write(uploaded_file.read())
        temp_file.close()

        return temp_file.name