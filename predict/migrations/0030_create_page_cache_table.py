from django.core.management import call_command
from django.db import migrations


def create_cache_tables(apps, schema_editor):
    # Creates any missing DatabaseCache table (e.g. the new "pages" cache).
    # Idempotent; the deploy workflow runs migrate but not createcachetable.
    call_command("createcachetable", database=schema_editor.connection.alias, verbosity=0)


class Migration(migrations.Migration):

    dependencies = [
        ("predict", "0029_slipbatch_void_status"),
    ]

    operations = [
        migrations.RunPython(create_cache_tables, migrations.RunPython.noop),
    ]
